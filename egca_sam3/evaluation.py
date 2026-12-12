"""Single metric implementation: official Ultralytics 8.4.100 and fixed external-mask conversion."""
import ast,argparse,hashlib,json,os,csv
from pathlib import Path
from types import SimpleNamespace

def to_canvas(boxes, masks, original_shape, canvas_shape, ratio_pad, mask_shape):
    """Native masks -> loader resize -> letterbox -> evaluation mask resolution.

    ratio_pad uses the official loader's (height_ratio,width_ratio), (left,top).
    No ground truth, model confidence, or quality score affects this conversion.
    """
    import cv2
    import numpy as np
    import torch
    from torch.nn import functional as F
    from ultralytics.utils import ops
    original_h, original_w = original_shape
    if masks.shape != (len(boxes), original_h, original_w):
        raise RuntimeError('Native mask dimensions do not match their source image')
    (ratio_h, ratio_w), (left, top) = ratio_pad
    resized_h, resized_w = round(original_h * ratio_h), round(original_w * ratio_w)
    canvas_h, canvas_w = canvas_shape
    left, top = int(left), int(top)
    if top < 0 or left < 0 or top + resized_h > canvas_h or left + resized_w > canvas_w:
        raise RuntimeError('Official resize/padding metadata does not fit the evaluation canvas')
    transformed_boxes = np.asarray(boxes, np.float32).copy()
    transformed_boxes[:, [0, 2]] = transformed_boxes[:, [0, 2]] * ratio_w + left
    transformed_boxes[:, [1, 3]] = transformed_boxes[:, [1, 3]] * ratio_h + top
    transformed_boxes = torch.from_numpy(transformed_boxes)
    ops.clip_boxes(transformed_boxes, canvas_shape)
    converted = []
    for start in range(0, len(masks), 16):
        # Conversion is float/bilinear, thresholded once at the final resolution.
        part = np.zeros((min(16, len(masks) - start), canvas_h, canvas_w), np.float32)
        for j, mask in enumerate(masks[start:start + 16]):
            part[j, top:top + resized_h, left:left + resized_w] = cv2.resize(
                mask.astype(np.float32), (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(part)[:, None]
        if tuple(canvas_shape) != tuple(mask_shape):
            tensor = F.interpolate(tensor, size=mask_shape, mode='bilinear', align_corners=False)
        converted.append((tensor[:, 0] > .5).to(torch.uint8))
    return transformed_boxes, (torch.cat(converted) if converted else torch.zeros((0, *mask_shape), dtype=torch.uint8))

def make_validator(output, dataset, args):
    import torch
    from ultralytics.models.yolo.segment import SegmentationValidator
    validator = SegmentationValidator(save_dir=output, args=args)
    validator.device = torch.device('cpu')
    validator.stride = 32
    validator.training = False
    validator.data = dataset
    validator.iouv = validator.iouv.to(validator.device)
    validator.init_metrics(SimpleNamespace(names={0: 'tree'}, end2end=False))
    return validator

def self_test(folder, args):
    """Test external conversion and unchanged official matcher on actual targets."""
    import numpy as np
    import torch
    dataset = dict(path=folder, test=str(folder / 'images'), names={0: 'tree'}, nc=1, channels=3)
    validator = make_validator(folder / 'self_test', dataset, args)
    boxes = np.asarray([[10., 20., 30., 40.]], np.float32)
    masks = np.zeros((1, 60, 80), bool)
    masks[0, 20:40, 10:30] = True
    transformed, result = to_canvas(boxes, masks, (60, 80), (72, 96), ((1., 1.), (8, 6)), (72, 96))
    assert torch.equal(transformed, torch.tensor([[18., 26., 38., 46.]]))
    assert result.sum() == 400 and result[0, 26:46, 18:38].all()
    empty_boxes, empty_masks = to_canvas(np.zeros((0, 4), np.float32), np.zeros((0, 60, 80), bool),
                                        (60, 80), (72, 96), ((1., 1.), (8, 6)), (18, 24))
    assert empty_boxes.shape == (0, 4) and empty_masks.shape == (0, 18, 24)
    truth = dict(bboxes=transformed, cls=torch.zeros(1), masks=result.float())
    prediction = dict(bboxes=transformed, cls=torch.zeros(1), masks=result)
    perfect = validator._process_batch(prediction, truth)
    assert perfect['tp'].all() and perfect['tp_m'].all()
    duplicate = dict(bboxes=transformed.repeat(2, 1), cls=torch.zeros(2), masks=result.repeat(2, 1, 1))
    processed = validator._process_batch(duplicate, truth)
    assert np.all(processed['tp'].sum(0) == 1) and np.all(processed['tp_m'].sum(0) == 1)
    dump(folder / 'official_self_test.json', dict(passed=True, checks=[
        'resize_pad_box_mask_alignment', 'empty_predictions', 'perfect_match_at_all_ten_IoUs',
        'duplicate_one_to_one_matching']))


METRICS=('Box_Precision','Box_Recall','Box_mAP50','Box_mAP50_95','Mask_Precision','Mask_Recall','Mask_mAP50','Mask_mAP50_95')
AP_SHA='71e30f809e21063adba9b91eeeae3bbfde9cd2ceb9730af6519d20dab45ac5ba'
HERE=Path(__file__).resolve().parent

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def adapter_ast_hash():
    tree=ast.parse(Path(__file__).read_text(encoding='utf-8'))
    return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
            for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('to_canvas','make_validator','self_test')}

def official_runtime():
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
    import torch,ultralytics
    from ultralytics.utils import metrics
    if ultralytics.__version__!='8.4.100':raise RuntimeError('Evaluation must run in its isolated official 8.4.100 process')
    node=next(n for n in ast.parse(Path(metrics.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='compute_ap')
    if hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()!=AP_SHA:raise RuntimeError('Official AP function changed')
    lock=json.loads((HERE/'evaluation_lock.json').read_text())
    if adapter_ast_hash()!=lock['external_adapter_ast']:raise RuntimeError('External mask adapter differs from frozen official experiment')
    vendor=Path(ultralytics.__file__).resolve().parent
    for rel,digest in lock['official_sources'].items():
        if file_sha(vendor/rel)!=digest:raise RuntimeError('Pinned official evaluator source changed: '+rel)
    torch.set_num_threads(4)
    return torch

def evaluate(spec):
    import numpy as np
    torch=official_runtime();dataset=Path(spec['dataset']);output=Path(spec['output']);output.mkdir(parents=True,exist_ok=True)
    args=dict(task='segment',mode='val',split=spec['split'],imgsz=640,batch=1,workers=0,rect=True,mask_ratio=4,overlap_mask=True,
              conf=.001,iou=float(spec['nms']),max_det=300,plots=False,save_json=False,save_txt=False,device='cpu',compile=False)
    self_test(output/'official_checks',args)
    data=dict(path=dataset,train=str(dataset/'images/train'),val=str(dataset/'images/val'),test=str(dataset/'images/test'),names={0:'tree'},nc=1,channels=3)
    if spec.get('data_yaml'):
        from ultralytics.data.utils import check_det_dataset
        data=check_det_dataset(spec['data_yaml'],autodownload=False)
        if data['names']!={0:'tree'}:raise ValueError('Official evaluation requires the registered single tree class')
    scenarios=spec['scenarios'];validators={name:make_validator(output/'metrics'/name,data,args) for name in scenarios}
    primary=next(iter(validators.values()));loader=primary.get_dataloader(data[spec['split']],batch_size=1)
    artifacts={}
    cache_root=Path(spec['cache']).resolve()
    cache_files=[Path(p) for p in spec['cache_files']] if spec.get('cache_files') is not None else sorted(cache_root.glob('*.npz'))
    if any(not p.resolve().is_relative_to(cache_root) or p.suffix!='.npz' for p in cache_files):raise RuntimeError('Region cache view escapes the original prediction cache')
    if spec.get('parent_combined_report') and file_sha(spec['parent_combined_report'])!=spec['parent_combined_report_sha256']:raise RuntimeError('Combined source report changed during regional evaluation')
    for p in cache_files:
        with np.load(p,allow_pickle=False) as z:
            name=str(z['image_name'].item())
            if name in artifacts:raise RuntimeError('Duplicate image cache')
            if 'expected_signature' in spec and str(z['signature'].item())!=spec['expected_signature']:raise RuntimeError('Mixed prediction cache signature')
            artifacts[name]=p
    expected_names=[Path(p).name for p in loader.dataset.im_files]
    if len(expected_names)!=len(artifacts) or set(expected_names)!=set(artifacts):raise RuntimeError('Prediction cache and official test/validation image membership differ')
    inputs={};counts={m:0 for m in scenarios};geometry=[];gt=0
    count_rows=[]
    for batch_index,raw in enumerate(loader):
        batch=primary.preprocess(raw);image=Path(batch['im_file'][0]);name=image.name
        with np.load(artifacts[name],allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
        h,w=int(values['height']),int(values['width'])
        if tuple(batch['ori_shape'][0])!=(h,w):raise RuntimeError('Cached prediction image geometry changed')
        target=primary._prepare_batch(0,batch);canvas=tuple(batch['img'].shape[-2:]);mask_shape=tuple(target['masks'].shape[-2:])
        converted={};box=None
        for settings in scenarios.values():
            key=settings['mask_key']
            if key in converted:continue
            masks=np.unpackbits(values[key],axis=-1)[...,:w].astype(bool)
            tb,tm=to_canvas(values['boxes'],masks,(h,w),canvas,batch['ratio_pad'][0],mask_shape)
            if box is not None and not torch.equal(box,tb):raise RuntimeError('Mask path changed detector boxes')
            box=tb;converted[key]=(tm,masks)
        for method,settings in scenarios.items():
            conf=values['conf'];alpha=float(settings['alpha']);q=values[settings['score_key']]
            canvas_masks,native_masks=converted[settings['mask_key']]
            if settings.get('geometry_scoring'):
                from .scoring import anchor_candidates, final_scores
                score=final_scores(conf,q,values['boxes'],native_masks)
                eligible=anchor_candidates(conf,q)
                ids=eligible[np.argsort(-score[eligible],kind='stable')]
            else:
                score=conf.copy() if alpha==0 else conf*np.maximum(np.clip(q,0,1),1e-6)**alpha
                ids=np.flatnonzero(score>args['conf']);ids=ids[np.argsort(-score[ids],kind='stable')][:args['max_det']]
            if not np.isfinite(score).all():raise RuntimeError('Nonfinite instance score')
            masks=canvas_masks[ids].clone()
            gate=values[settings['gate_key']][ids]<=float(settings.get('threshold',.25));masks[torch.from_numpy(gate)]=0
            pred=dict(bboxes=box[ids],cls=torch.from_numpy(values['classes'][ids]).float(),conf=torch.from_numpy(score[ids].astype(np.float32)),masks=masks)
            validators[method].update_metrics([pred],batch);counts[method]+=len(ids)
            if settings.get('geometry_scoring') and 'count_threshold' in spec:
                from .scoring import predicted_count
                predicted=predicted_count(ids,score,gate,native_masks,spec['count_threshold'])
                count_rows.append(dict(image=name, ground_truth=len(target['cls']), predicted=predicted))
        gt+=len(target['cls']);geometry.append(dict(image=name,GT=len(target['cls']),canvas_shape=canvas,mask_shape=mask_shape))
        from ultralytics.data.utils import img2label_paths
        label=Path(img2label_paths([str(image)])[0])
        for p in (image,label):inputs[str(p)]=file_sha(p)
        print(f'[{spec["name"]} official84100 {spec["split"]}] {batch_index+1}/{len(loader)}',flush=True)
    results={}
    for name,v in validators.items():
        v.get_stats();values=dict(zip(METRICS,map(float,v.metrics.mean_results())))
        if not np.isfinite(list(values.values())).all():raise RuntimeError('Nonfinite official metrics')
        results[name]=values
    if 'baseline' in results and 'D_mask_only' in results:
        if any(abs(results['baseline'][k]-results['D_mask_only'][k])>1e-12 for k in METRICS[:4]):raise RuntimeError('Mask-only changed frozen box metrics')
    replay={}
    if spec.get('reference'):
        reference=json.loads(Path(spec['reference']).read_text())
        if reference['parameters']!=args:raise RuntimeError('Official evaluation settings changed')
        if reference['images']!=len(loader) or reference['GT_instances']!=gt:raise RuntimeError('Historical split/GT count changed')
        for method,old_name in spec.get('reference_methods',{}).items():
            error=max(abs(results[method][k]-reference['results'][old_name][k]) for k in METRICS)
            if error>1e-12:raise RuntimeError(f'Historical metrics replay failed: {method} max_delta={error}')
            replay[method]=error
        old_root=spec.get('historical_dataset_root',str(dataset))
        for old_path,digest in reference.get('input_hashes',{}).items():
            old=Path(old_path)
            try:p=dataset/old.relative_to(old_root)
            except ValueError:raise RuntimeError('Unexpected historical input path')
            if str(p) not in inputs or inputs[str(p)]!=digest:raise RuntimeError('Historical evaluation input changed: '+str(p))
    report=dict(dataset=spec['name'],seed=spec['seed'],split=spec['split'],primary_method=spec.get('primary_method','D' if 'D' in scenarios else next(iter(scenarios))),extension_is_optional='D' in scenarios,
                official_version='8.4.100',official_compute_ap_ast_sha=AP_SHA,evaluation_code_sha256=file_sha(__file__),external_adapter_ast=adapter_ast_hash(),parameters=args,
                images=len(loader),GT_instances=gt,results=results,kept_predictions=counts,input_hashes=inputs,scenarios=scenarios,
                data_yaml=spec.get('data_yaml'),data_yaml_sha256=file_sha(spec['data_yaml']) if spec.get('data_yaml') else None,
                region=spec.get('region','combined'),parent_combined_report=spec.get('parent_combined_report'),parent_combined_report_sha256=spec.get('parent_combined_report_sha256'),
                exact_reference_replay=replay,full_yolo_model_val=False,model_selection=spec.get('selection','Fixed historical validation-selected original D; no test tuning'))
    if count_rows:
        from .scoring import count_metrics
        report['counting']=dict(threshold=spec['count_threshold'], **count_metrics(
            [r['ground_truth'] for r in count_rows], [r['predicted'] for r in count_rows]))
        with (output/'per_image_counts.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['image','ground_truth','predicted'])
            writer.writeheader();writer.writerows(count_rows)
    if 'weights_sha256' in spec:
        report['weights_sha256']=spec['weights_sha256']
    dump(output/'official_metrics.json',report);dump(output/'test_comparison.json',report);dump(output/'image_geometry_audit.json',geometry)
    with (output/'official_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['method',*METRICS]);writer.writeheader()
        for name,result in results.items():writer.writerow(dict(method=name,**result))
    print('OFFICIAL_RESULTS',json.dumps(results),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);a=p.parse_args();evaluate(json.loads(a.spec.read_text(encoding='utf-8')))
