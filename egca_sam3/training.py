"""Final D training only. All reported metrics use evaluation.py (official 8.4.100)."""
import csv,gc,json,random,time,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from .adapter import DecoderAdapter, __file__ as adapter_path
from .common import (METRICS,POLICY,Timer,detection,dump,elapsed,fingerprint,identities,images,label_data,save_pt,seed,sha)
from .objective import fuse_scores,loss,result_key,sample

def training_config(plan):
    keys = ('epochs', 'patience', 'val_interval', 'lr', 'weight_decay', 'prompt_batch',
            'train_cap', 'backgrounds', 'background_weight', 'perturb_probability',
            'augmentation', 'match_iou', 'identity_gap', 'seed', 'amp', 'quality_weight',
            'hard_fraction', 'alphas', 'validation')
    return {k: plan[k] for k in keys}


def data_identity(plan, splits=('train', 'val')):
    return fingerprint({s: [dict(name=p.name, image=sha(p),
        label=sha(Path(plan['dataset'])/'labels'/s/(p.stem+'.txt'))) for p in images(plan['dataset'], s, plan.get('data_yaml'))]
        for s in splits})


def image_signature(res, image):
    return fingerprint(dict(resources=res['data'], image=sha(image)))


def npz_save(path, **values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    try:
        np.savez_compressed(tmp, **values); tmp.replace(path)
    finally:
        if tmp.exists(): tmp.unlink()


def detector_cache(plan, res, shared, split, i, image, model=None):
    path = shared/'yolo'/split/f'{i:05d}.npz'
    sig = image_signature(res, image)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z['signature'].item()) != sig or str(z['image_name'].item()) != image.name:
                raise RuntimeError(f'Stale YOLO cache: {path}; restore config or use a new output root')
            return z['boxes'].copy(), z['conf'].copy(), z['classes'].copy()
    if model is None:
        raise FileNotFoundError(f'Missing {path}; run prepare (test creates its own detector cache)')
    boxes, conf, classes = detection(model, image, plan)
    if np.any(classes != 0): raise ValueError('Expected single tree class 0')
    npz_save(path, signature=np.asarray(sig), image_name=np.asarray(image.name),
             boxes=boxes, conf=conf, classes=classes)
    return boxes, conf, classes


def validate_prepared(plan, res, shared):
    path = shared/'prepared.json'
    if not path.exists(): raise FileNotFoundError('Run prepare first')
    state = json.loads(path.read_text(encoding='utf-8'))
    if state['resources'] != res['data'] or state['data_identity'] != data_identity(plan):
        raise RuntimeError('Prepared data/resources changed; use a new output root or restore configuration')
    return state


def prepare(plan,res,shared):
    """Cache real YOLO candidates for train/validation; no prompt perturbation bank."""
    from ultralytics import YOLO
    model=YOLO(plan['yolo'])
    for split in ('train','val'):
        paths=images(plan['dataset'],split,plan.get('data_yaml'));timer=Timer(len(paths),f'{plan["name"]} prepare {split}')
        for i,image in enumerate(paths):
            started=time.perf_counter();boxes,conf,classes=detector_cache(plan,res,shared,split,i,image,model)
            if np.any(classes!=0):raise ValueError('Expected tree class 0')
            timer.report(i+1,started,f'detections={len(boxes)}')
    dump(shared/'prepared.json',dict(resources=res['data'],data_identity=data_identity(plan),policy=POLICY))
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()


def mine(plan, res, shared):
    """Once, TRAIN ONLY: original SAM segmentation errors. Save scalars, not features/masks."""
    state = validate_prepared(plan, res, shared)
    adapter = DecoderAdapter(plan)
    counts = dict(positive=0, failed_positive=0, good_positive=0, background=0,
                  nonempty_background=0, ignored=0)
    paths = images(plan['dataset'], 'train', plan.get('data_yaml'))
    timer = Timer(len(paths), f'{plan["name"]} mine TRAIN ONLY')
    for i, image in enumerate(paths):
        started = time.perf_counter()
        output = shared/'mining'/f'{i:05d}.npz'
        label = Path(plan['dataset'])/'labels'/'train'/(image.stem+'.txt')
        sig = fingerprint(dict(image=image_signature(res, image), label=sha(label)))
        boxes, conf, _ = detector_cache(plan, res, shared, 'train', i, image)
        if output.exists():
            with np.load(output, allow_pickle=False) as z:
                if str(z['signature'].item()) != sig:
                    raise RuntimeError(f'Stale training-error shard: {output}')
                ids, biou, area = z['ids'], z['baseline_iou'], z['baseline_area']
        else:
            f = adapter.extract(image)
            gt, gm, _ = label_data(plan['dataset'], 'train', image, f['height'], f['width'])
            ids = identities(boxes, gt, plan['match_iou'], plan['identity_gap'])
            eligible = np.flatnonzero(ids >= -1)
            masks, _ = adapter.predict_details(f, boxes[eligible])
            biou = np.full(len(boxes), -1., np.float32)
            area = np.zeros(len(boxes), np.int64)
            for p, mask in zip(eligible, masks):
                area[p] = np.count_nonzero(mask)
                if ids[p] >= 0:
                    truth = np.asarray(gm[ids[p]], bool)
                    inter = np.count_nonzero(truth & mask)
                    biou[p] = inter/max(np.count_nonzero(truth)+area[p]-inter, 1)
            npz_save(output, signature=np.asarray(sig), image_name=np.asarray(image.name),
                     ids=ids, baseline_iou=biou, baseline_area=area)
            del f, masks
        counts['positive'] += int((ids >= 0).sum())
        counts['failed_positive'] += int(((ids >= 0) & (biou < .5)).sum())
        counts['good_positive'] += int(((ids >= 0) & (biou >= .5)).sum())
        counts['background'] += int((ids == -1).sum())
        counts['nonempty_background'] += int(((ids == -1) & (area > 0)).sum())
        counts['ignored'] += int((ids == -2).sum())
        progress = timer.report(i+1, started, f'eligible={int((ids >= -1).sum())}')
        dump(shared/'mining_progress.json', progress)
    dump(shared/'mining_manifest.json', dict(resources=res['data'], data_identity=state['data_identity'],
         split='train', counts=counts, images=len(paths), seconds=time.perf_counter()-timer.started,
         GT_used_for='training identity and difficulty only', validation_or_test_mining=False))


def mining_arrays(shared, res, plan, image, i, boxes, gt):
    path = shared/'mining'/f'{i:05d}.npz'
    sig = fingerprint(dict(image=image_signature(res, image),
        label=sha(Path(plan['dataset'])/'labels'/'train'/(image.stem+'.txt'))))
    with np.load(path, allow_pickle=False) as z:
        if str(z['signature'].item()) != sig or str(z['image_name'].item()) != image.name:
            raise RuntimeError(f'Stale mining data: {path}')
        ids = z['ids'].copy()
        if not np.array_equal(ids, identities(boxes, gt, plan['match_iou'], plan['identity_gap'])):
            raise RuntimeError('Candidate identity changed since mining')
        return ids, z['baseline_iou'].copy(), z['baseline_area'].copy()


def _baseline_masks(adapter, res, shared, split, i, image, f, boxes):
    """Optional deployment outputs for VAL/TEST, no GT in the prediction-cache signature."""
    output = shared/'baseline_predictions'/split/f'{i:05d}.npz'
    sig = image_signature(res, image)
    if output.exists():
        with np.load(output, allow_pickle=False) as z:
            if str(z['signature'].item()) != sig: raise RuntimeError(f'Stale baseline replay: {output}')
            if int(z['count']) != len(boxes): raise RuntimeError('Baseline candidate count changed')
            arr = np.unpackbits(z['mask_bits'], axis=-1)[..., :f['width']].astype(bool)
            return list(arr), z['quality'].copy()
    adapter.restore()
    masks, quality = adapter.predict_details(f, boxes)
    shape = (0, f['height'], (f['width']+7)//8)
    bits = np.packbits(np.stack(masks), axis=-1) if masks else np.zeros(shape, np.uint8)
    npz_save(output, signature=np.asarray(sig), count=np.asarray(len(boxes)), mask_bits=bits, quality=quality)
    return masks, quality


def _cpu_state(adapter):
    return {k: v.detach().cpu().clone() for k, v in adapter.decoder.state_dict().items()}


def train(plan, res, shared, work, variant, resume=False):
    prepared = validate_prepared(plan, res, shared)
    mining = json.loads((shared/'mining_manifest.json').read_text(encoding='utf-8'))
    if mining['resources'] != res['data'] or mining['data_identity'] != prepared['data_identity']:
        raise RuntimeError('Run mine with current training data/configuration')
    seed(plan['seed']); adapter = DecoderAdapter(plan)
    optimizer = torch.optim.AdamW([p for p in adapter.decoder.parameters() if p.requires_grad],
                                 lr=plan['lr'], weight_decay=plan['weight_decay'])
    enabled = plan['amp'] == 'fp16' and adapter.device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=enabled)
    rng = np.random.default_rng(plan['seed'])
    history, first, best, best_epoch = [], 1, None, 0
    if resume:
        last = torch.load(work/'last.pt', map_location='cpu', weights_only=False)
        _validate_checkpoint(last, plan, res, prepared, variant)
        adapter.restore(last['decoder']); optimizer.load_state_dict(last['optimizer'])
        scaler.load_state_dict(last['scaler']); rng.bit_generator.state = last['rng_numpy']
        torch.set_rng_state(last['rng_torch']); random.setstate(last['rng_python'])
        if torch.cuda.is_available() and last['rng_cuda'] is not None:
            torch.cuda.set_rng_state_all(last['rng_cuda'])
        history, first, best, best_epoch = last['history'], last['epoch']+1, last['best'], last['best_epoch']
    elif (work/'last.pt').exists():
        raise RuntimeError('Training exists; use --resume or a new output root')
    paths = images(plan['dataset'], 'train', plan.get('data_yaml'))
    for epoch in range(first, plan['epochs']+1):
        started = time.perf_counter(); loss_sum = mask_sum = q_sum = 0.; count = skips = updates = 0
        sampled = dict(positive=0, failed_positive=0, background=0, nonempty_background=0)
        image_order = np.random.default_rng(np.random.SeedSequence([plan['seed'], epoch, 7919])).permutation(len(paths))
        for j, i in enumerate(image_order, 1):
            image = paths[int(i)]
            boxes, conf, _ = detector_cache(plan, res, shared, 'train', int(i), image)
            bgr = cv2.imread(str(image))
            if bgr is None: raise FileNotFoundError(image)
            h, w = bgr.shape[:2]; del bgr
            gt, gm, _ = label_data(plan['dataset'], 'train', image, h, w)
            ids, biou, barea = mining_arrays(shared, res, plan, image, int(i), boxes, gt)
            sample_rng = np.random.default_rng(np.random.SeedSequence([plan['seed'], epoch, int(i), 104729]))
            chosen = sample(ids, conf, biou, barea, plan['train_cap'], plan['backgrounds'],
                            sample_rng, variant, plan['hard_fraction'])
            if not len(chosen): continue
            sampled['positive'] += int((ids[chosen] >= 0).sum())
            sampled['failed_positive'] += int(((ids[chosen] >= 0) & (biou[chosen] < .5)).sum())
            sampled['background'] += int((ids[chosen] == -1).sum())
            sampled['nonempty_background'] += int(((ids[chosen] == -1) & (barea[chosen] > 0)).sum())
            f = adapter.to_device(adapter.extract(image))
            prompts = boxes[chosen].copy()
            for start in range(0, len(chosen), plan['prompt_batch']):
                take = chosen[start:start+plan['prompt_batch']]
                target_array = np.stack([np.asarray(gm[ids[p]], np.float32) if ids[p] >= 0
                                        else np.zeros((h, w), np.float32) for p in take])
                y = torch.from_numpy(target_array[:, None]).to(adapter.device)
                optimizer.zero_grad(set_to_none=True)
                amp = plan['amp'] != 'off' and adapter.device.type == 'cuda'
                dtype = torch.bfloat16 if plan['amp'] == 'bf16' else torch.float16
                with torch.autocast(device_type=adapter.device.type, dtype=dtype, enabled=amp):
                    logits, qs = adapter.decode(f, prompts[start:start+len(take)])
                    total, terms = loss(adapter.native_logits(logits, f), qs, y, plan, variant,
                                        float(adapter.model.mask_threshold))
                if not torch.isfinite(total): raise RuntimeError(f'Nonfinite loss: {image.name}')
                scaler.scale(total).backward(); scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(adapter.decoder.parameters(), 1.)
                if not torch.isfinite(norm) and not scaler.is_enabled(): raise RuntimeError('Nonfinite decoder gradient')
                previous = scaler.get_scale(); scaler.step(optimizer); scaler.update()
                skipped = scaler.get_scale() < previous
                skips += int(skipped); updates += int(not skipped)
                n = len(take); count += n
                loss_sum += float(total.detach())*n; mask_sum += terms['mask_loss']*n; q_sum += terms['quality_loss']*n
            if j == 1 or j % 25 == 0 or j == len(paths):
                print(f'[{plan["name"]}/{variant}] epoch={epoch} image={j}/{len(paths)} '
                      f'loss={loss_sum/max(count, 1):.5f}', flush=True)
            del f
        if count == 0: raise RuntimeError('No training samples')
        row = dict(epoch=epoch, loss=loss_sum/count, mask_loss=mask_sum/count, quality_loss=q_sum/count,
                   samples=count, sampled=sampled, optimizer_updates=updates, amp_skipped_updates=skips,
                   train_seconds=time.perf_counter()-started)
        if epoch % plan['val_interval'] == 0 or epoch == plan['epochs']:
            state = _cpu_state(adapter)
            proposed, raw, seconds = validation(adapter, plan, res, shared, work, state)
            row.update(proposed); row['mask_only'] = raw; row['validation_seconds'] = seconds
            if best is None or result_key(proposed) > result_key(best):
                best, best_epoch = proposed, epoch
                save_pt(work/'best.pt', dict(decoder=state, epoch=epoch, validation=proposed,
                    mask_only_validation=raw, resources=res, data_identity=prepared['data_identity'],
                    training_config=training_config(plan), variant=variant))
            print(f'[val/{variant}] AP50={proposed["Mask_mAP50"]:.6f} AP5095={proposed["Mask_mAP50_95"]:.6f} '
                  f'mask_only_AP50={raw["Mask_mAP50"]:.6f} alpha={proposed["alpha"]} best={best_epoch}', flush=True)
        row['epoch_seconds'] = time.perf_counter()-started
        history.append(row)
        mean_train = float(np.mean([r['train_seconds'] for r in history[-4:]]))
        val_times = [r['validation_seconds'] for r in history if 'validation_seconds' in r]
        remaining_epochs = max(plan['epochs']-epoch, 0)
        remaining_vals = plan['epochs']//plan['val_interval']-epoch//plan['val_interval']
        if plan['epochs'] % plan['val_interval']: remaining_vals += 1
        eta = mean_train*remaining_epochs + (float(np.mean(val_times[-3:]))*remaining_vals if val_times else 0.)
        dump(work/'training_history.json', history)
        dump(work/'training_time.json', dict(train_seconds_per_epoch=mean_train,
             validation_seconds_per_pass=float(np.mean(val_times)) if val_times else None,
             estimated_max_budget_remaining_seconds=eta, early_stop_may_shorten=True))
        print(f'[time/{variant}] epoch={elapsed(row["epoch_seconds"])} budget_ETA~{elapsed(eta)}', flush=True)
        save_pt(work/'last.pt', dict(decoder=_cpu_state(adapter), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), rng_numpy=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
            rng_python=random.getstate(), rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            history=history, epoch=epoch, best=best, best_epoch=best_epoch, resources=res,
            data_identity=prepared['data_identity'], training_config=training_config(plan), variant=variant))
        if epoch % plan['val_interval'] == 0 and best_epoch and epoch-best_epoch >= plan['patience']:
            print(f'[early stop/{variant}] no improvement for {epoch-best_epoch} epochs', flush=True); break
    if best is None: raise RuntimeError('No validation-selected checkpoint')
    plot(work)


def _validate_checkpoint(ck, plan, res, prepared, variant):
    if (ck['resources'] != res or ck['data_identity'] != prepared['data_identity']
        or ck['training_config'] != training_config(plan) or ck['variant'] != variant):
        raise RuntimeError('Checkpoint/config/data changed; restore the original invocation or use a new output root')


def check(plan, res, shared):
    from ultralytics import YOLO
    seed(plan['seed']); adapter = DecoderAdapter(plan); yolo = YOLO(plan['yolo'])
    found = False
    for image in images(plan['dataset'], 'train', plan.get('data_yaml'))[:20]:
        boxes, conf, classes = detection(yolo, image, plan)
        if not len(boxes): continue
        f = adapter.cold_parity(image, boxes[0])
        gt, gm, _ = label_data(plan['dataset'], 'train', image, f['height'], f['width'])
        ids = identities(boxes, gt, plan['match_iou'], plan['identity_gap'])
        candidates = np.flatnonzero(ids >= -1)
        if not len(candidates): continue
        p = int(candidates[0]); found = True; break
    if not found: raise RuntimeError('No smoke-test candidate in first 20 training images')
    f = adapter.to_device(f)
    logits, q = adapter.decode(f, boxes[[p]])
    truth = np.asarray(gm[ids[p]], np.float32) if ids[p] >= 0 else np.zeros((f['height'], f['width']), np.float32)
    total, _ = loss(adapter.native_logits(logits, f), q, torch.from_numpy(truth[None, None]).to(adapter.device),
                    plan, 'D', float(adapter.model.mask_threshold))
    total.backward()
    learned = [name for name, param in adapter.model.named_parameters()
               if param.grad is not None and bool(param.grad.abs().sum() > 0)]
    if not learned or any('sam_mask_decoder.' not in n for n in learned):
        raise RuntimeError('Decoder-only gradient invariant failed')
    if not any('iou_prediction_head' in n for n in learned):
        raise RuntimeError('Existing IoU head received no supervised gradient')
    if any(p.requires_grad for n, p in adapter.model.named_parameters() if 'sam_mask_decoder.' not in n):
        raise RuntimeError('Frozen encoder unexpectedly trainable')
    dump(shared/'check.json', dict(resources=res, decoder_only_gradients=True,
         iou_head_gradient=True, official_single_prompt_parity='exact', raw_feature_replay='allclose',
         trainable_parameters=sum(p.numel() for p in adapter.decoder.parameters()),
         total_loss=float(total.detach()), gradient_parameters=learned))
    print('PASS: official replay, decoder-only autograd, supervised existing quality head', flush=True)


def plot(work):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = json.loads((work/'training_history.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for k in ('loss', 'mask_loss', 'quality_loss'):
        axes[0].plot([r['epoch'] for r in history], [r[k] for r in history], label=k)
    valid = [r for r in history if 'Mask_mAP50' in r]
    for k in ('Mask_mAP50', 'Mask_mAP50_95'):
        axes[1].plot([r['epoch'] for r in valid], [r[k] for r in valid], label='joint '+k)
        axes[1].plot([r['epoch'] for r in valid], [r['mask_only'][k] for r in valid], '--', label='mask_only '+k)
    for k in ('Mask_Precision', 'Mask_Recall'):
        axes[2].plot([r['epoch'] for r in valid], [r[k] for r in valid], label=k)
    for ax in axes:
        ax.set_xlabel('Epoch'); ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(work/'training_curves.png', dpi=200)
    fig.savefig(work/'training_curves.pdf'); plt.close(fig)


def resources(plan):
    import ultralytics
    data=dict(sam=sha(plan['sam']),yolo=sha(plan['yolo']),sam_imgsz=plan['sam_imgsz'],sam_conf=plan['sam_conf'],yolo_imgsz=plan['yolo_imgsz'],yolo_conf=plan['yolo_conf'],nms=plan['nms'],max_det=plan['max_det'],identity_iou=plan['match_iou'],identity_gap=plan['identity_gap'],versions=dict(torch=str(torch.__version__),ultralytics=ultralytics.__version__,cv2=cv2.__version__),
              code={'adapter.py':sha(adapter_path),
                    **{n:sha(Path(__file__).with_name(n)) for n in ['common.py','labels.py']}})
    if plan.get('data_yaml'):data['data_yaml_sha256']=sha(plan['data_yaml'])
    sources = ('training.py', 'objective.py', 'evaluation.py', 'evaluation_lock.json',
               '__main__.py', 'config.py', 'inference.py', 'native_validation.py')
    return dict(data=data,code={n:sha(Path(__file__).with_name(n)) for n in sources},policy=POLICY)

def predict_cache(adapter,plan,res,shared,split,state,folder,include_baseline=True):
    from ultralytics import YOLO
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);model=YOLO(plan['yolo']) if split=='test' else None
    digest=hashlib.sha256()
    for key,value in state.items():digest.update(key.encode());digest.update(value.numpy().tobytes())
    sig=fingerprint(dict(resources=res['data'],state=digest.hexdigest(),split=split))
    started=time.perf_counter()
    paths=images(plan['dataset'],split,plan.get('data_yaml'))
    for i,image in enumerate(paths):
        boxes,conf,classes=detector_cache(plan,res,shared,split,i,image,model)
        adapter.restore(state);f=adapter.extract(image)
        baseline = {}
        if include_baseline:
            bm,bq=_baseline_masks(adapter,res,shared,split,i,image,f,boxes)
        adapter.restore(state);dm,dq=adapter.predict_details(f,boxes)
        def bits(m):return np.packbits(np.asarray(m,bool),axis=-1) if len(m) else np.zeros((0,f['height'],(f['width']+7)//8),np.uint8)
        if include_baseline:
            baseline = dict(b000_bits=bits(bm), b000_quality=bq)
        npz_save(folder/f'{i:05d}.npz',signature=np.asarray(sig),image_name=np.asarray(image.name),height=np.asarray(f['height']),width=np.asarray(f['width']),boxes=boxes,conf=conf,classes=classes,
                 b100_bits=bits(dm),b100_quality=dq,**baseline)
        print(f'[{plan["name"]} D {split} predictions] {i+1}/{len(paths)}',flush=True)
    adapter.restore(state)
    return sig,time.perf_counter()-started

def evaluate_cache(plan,work,split,cache,sig,alphas):
    from .inference import official,scenarios
    methods={}
    for alpha in alphas:
        if 'baseline' not in methods:methods['baseline']=scenarios(alpha)['baseline']
        methods[f'D_alpha_{alpha:g}']=scenarios(alpha)['D']
    spec=dict(root=str(Path(__file__).resolve().parent.parent),name=plan['name'],seed=plan['seed'],split=split,dataset=plan['dataset'],nms=plan['nms'],cache=str(cache),expected_signature=sig,
              output=str(work/'official'/split),scenarios=methods,data_yaml=plan.get('data_yaml'),selection='Validation Mask AP50, tie AP50-95; same target, official GT/masks/metric implementation')
    return official(spec)

def validation(adapter,plan,res,shared,work,state):
    cache=work/'validation_predictions'
    native = plan['validation'] == 'native'
    sig,seconds=predict_cache(adapter,plan,res,shared,'val',state,cache,include_baseline=not native)
    started=time.perf_counter()
    if native:
        from .native_validation import evaluate_native_cache
        proposed,raw=evaluate_native_cache(plan,work,cache)
        return proposed,raw,seconds+time.perf_counter()-started
    report=evaluate_cache(plan,work,'val',cache,sig,plan['alphas']);seconds+=time.perf_counter()-started
    options=[dict(alpha=a,**report['results'][f'D_alpha_{a:g}']) for a in plan['alphas']]
    return max(options,key=result_key),report['results']['D_alpha_0'],seconds
