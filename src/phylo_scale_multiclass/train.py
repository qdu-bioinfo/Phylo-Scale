import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import GraphMultiScaleDataset, load_graph_multiscale_assets
from .io_utils import write_json
from .metrics import CLASS_NAMES, confusion, multiclass_metrics
from .model import GraphMultiScalePhyloScale, predict_proba


def probability_rows(batch, logits):
    probabilities = predict_proba(logits).detach().cpu().numpy()
    return pd.DataFrame({
        "sample_id": list(batch["sample_id"]),
        "label": batch["label"].cpu().numpy(),
        "pred_label": probabilities.argmax(axis=1),
        **{f"prob_{name}": probabilities[:, k] for k, name in enumerate(CLASS_NAMES)},
    })


def build_model(cfg, data_dir, device):
    emb, edges, weights, indices, clusters = load_graph_multiscale_assets(data_dir, device)
    report = json.loads((Path(data_dir)/'prepare_report.json').read_text(encoding='utf-8'))
    expected = [f'cluster_{k}' for k in report['used_scales']]
    if list(clusters) != expected:
        raise ValueError(f'Scale mismatch: {list(clusters)} != {expected}')
    return GraphMultiScalePhyloScale(num_otu=len(indices), initial_node_embedding=emb,
        edge_index=edges, edge_weight=weights, otu_node_indices=indices,
        cluster_tensors=clusters, **cfg['model']).to(device)

def run_epoch(model, loader, device, class_weights, optimizer=None, aux_weight=0.0):
    training = optimizer is not None
    model.train(training)
    numerator, denominator = 0.0, 0.0
    rows, aux_probs = [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            x, y = batch['abundance'].to(device), batch['label'].to(device)
            if aux_weight > 0:
                logits, info = model(x, return_intermediates=True, compute_phylo_aux=True)
            else:
                logits, info = model(x), {}
            if logits.shape != (len(y), 5):
                raise ValueError(f'Incorrect output shape: {logits.shape}')
            main_sum = F.cross_entropy(logits, y, weight=class_weights, reduction='sum')
            batch_denom = class_weights[y].sum()
            loss = main_sum / batch_denom
            if aux_weight > 0:
                aux = info['phylo_logits']
                aux_probs.append(torch.softmax(aux, -1).detach().cpu().numpy())
                if training:
                    loss = loss + aux_weight * F.cross_entropy(aux, y, weight=class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; aborting without tuning parameters.')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Non-finite gradients.')
                optimizer.step()
            numerator += float(main_sum.detach())
            denominator += float(batch_denom)
            rows.append(probability_rows(batch, logits))
    predictions = pd.concat(rows, ignore_index=True)
    probabilities = predictions[[f'prob_{k}' for k in CLASS_NAMES]].to_numpy()
    metrics = multiclass_metrics(predictions.label, probabilities)
    if aux_probs:
        metrics.update({'phylo_aux_'+k: v for k, v in multiclass_metrics(predictions.label, np.concatenate(aux_probs)).items()})
    return numerator/denominator, metrics, predictions

def train_fold(cfg, fold, data_dir, split_file, output):
    output.mkdir(exist_ok=False)
    seed = cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device(cfg['device'])
    datasets = {s: GraphMultiScaleDataset(data_dir, s, cfg['abundance_transform'], split_file, fold) for s in ['train','val','test']}
    loaders = {s: DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False) for s,ds in datasets.items()}
    train_loader = DataLoader(datasets['train'], batch_size=cfg['batch_size'], shuffle=True)
    if len(datasets['train']) % cfg['batch_size'] == 1:
        raise ValueError('Singleton training batch would invalidate BatchNorm; explicitly choose another batch size.')
    model = build_model(cfg, data_dir, device)
    counts = np.bincount(datasets['train'].y, minlength=5)
    if not counts.all():
        raise ValueError('Training split is missing a class.')
    weights = torch.tensor(counts.sum()/(5*counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    fold_cfg = {**cfg, 'fold': fold, 'train_class_counts': counts.tolist(), 'class_weights': weights.cpu().tolist()}
    write_json(output/'run_config.json', fold_cfg)
    print(f'FOLD {fold}: '+str({s:len(ds) for s,ds in datasets.items()}), flush=True)
    print('scale_names:', model.phylo_branch.scale_names, flush=True)
    for name in model.phylo_branch.scale_names:
        print(name, 'actual_clusters=',len(getattr(model.phylo_branch,name+'_counts')),flush=True)
    print('auxiliary_head:', 'disabled: metrics omitted' if not cfg['phylo_aux_loss_weight'] else 'enabled',flush=True)
    best, best_epoch, bad, history = -float('inf'), 0, 0, []
    start = time.perf_counter()
    for epoch in range(1, cfg['epochs']+1):
        tl, tm, _ = run_epoch(model, train_loader, device, weights, optimizer, cfg['phylo_aux_loss_weight'])
        vl, vm, _ = run_epoch(model, loaders['val'], device, weights, aux_weight=cfg['phylo_aux_loss_weight'])
        history.append({'epoch':epoch,'train_loss':tl,'val_loss':vl,'train':tm,'val':vm})
        write_json(output/'history.json', history)
        print(f"fold={fold} epoch={epoch:03d} train_loss={tl:.5f} val_loss={vl:.5f} val_macro_auc={vm['macro_ovr_auc']:.5f} val_macro_f1={vm['macro_f1']:.5f}",flush=True)
        if vm['macro_ovr_auc'] > best:
            best, best_epoch, bad = vm['macro_ovr_auc'], epoch, 0
            torch.save({'model_state_dict':model.state_dict(),'config':fold_cfg,
                        'best_epoch':best_epoch,'best_val_score':best,'class_names':CLASS_NAMES},output/'best_model.pth')
        else:
            bad += 1
            if bad >= cfg['patience']:
                print('Early stopping on validation Macro OvR AUC.',flush=True)
                break
    checkpoint = torch.load(output/'best_model.pth',map_location=device,weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    test_loss, test_metrics, predictions = run_epoch(model, loaders['test'], device, weights, aux_weight=cfg['phylo_aux_loss_weight'])
    predictions.insert(0,'fold',fold)
    predictions.to_csv(output/'test_predictions.csv',index=False)
    pd.DataFrame(confusion(predictions.label,predictions[[f'prob_{k}' for k in CLASS_NAMES]].to_numpy()),
                 index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(output/'confusion_matrix.csv',index_label='true_class')
    result = {'fold':fold,'best_epoch':best_epoch,'best_val_score':best,'test_loss':test_loss,
              'test':test_metrics,'elapsed_seconds':time.perf_counter()-start,'config':fold_cfg}
    write_json(output/'metrics.json',result)
    print('FOLD COMPLETE',json.dumps(result['test']),flush=True)
    del model,optimizer
    torch.cuda.empty_cache()
    return result

def summarize(results, output, expected_ids):
    rows = [{'fold':r['fold'],'best_epoch':r['best_epoch'],'best_val_macro_ovr_auc':r['best_val_score'],
             'test_loss':r['test_loss'],'elapsed_seconds':r['elapsed_seconds'],**{'test_'+k:v for k,v in r['test'].items()}} for r in results]
    df = pd.DataFrame(rows)
    df.to_csv(output/'cv5_test_metrics.csv',index=False)
    summary = [{'metric':k,'mean':float(df[k].mean()),'std':float(df[k].std(ddof=1)) if len(df)>1 else None,
                'n_folds':len(df)} for k in df if k != 'fold']
    pd.DataFrame(summary).to_csv(output/'cv5_summary.csv',index=False)
    write_json(output/'cv5_summary.json',{'aggregation':'mean and sample std across folds','metrics':summary})
    oof = pd.concat([
        pd.read_csv(
            output / f'fold_{r["fold"]}' / 'test_predictions.csv',
            dtype={'sample_id': str}, keep_default_na=False,
        )
        for r in results
    ], ignore_index=True)
    if oof.sample_id.duplicated().any() or set(oof.sample_id) != set(expected_ids):
        raise ValueError('Expected exactly one out-of-fold test prediction per sample.')
    oof.to_csv(output/'oof_predictions.csv', index=False)
    p=oof[[f'prob_{k}' for k in CLASS_NAMES]].to_numpy()
    write_json(output/'oof_metrics.json',{'aggregation':'pooled OOF, not mean of fold metrics',
                                         'complete_five_folds':True,'metrics':multiclass_metrics(oof.label,p)})
    pd.DataFrame(confusion(oof.label,p),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(output/'oof_confusion_matrix.csv',index_label='true_class')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
