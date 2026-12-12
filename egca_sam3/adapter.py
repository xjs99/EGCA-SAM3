"""Differentiable Ultralytics SAM3 INTERACTIVE box path, with raw-feature reuse.

Do not call predict()/set_image() for the trainable forward: those APIs use
inference_mode. We call sam_prompt_encoder and sam_mask_decoder directly.
"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F


class DecoderAdapter:
    def __init__(self,plan):
        try:
            from ultralytics.models.sam.predict import SAM3Predictor
        except ImportError as exc:
            raise RuntimeError('Installed Ultralytics has no SAM3Predictor. Use the same SAM3-enabled '
                               'environment as previous experiments; do not change to semantic SAM3.') from exc
        self.plan=plan
        self.predictor=SAM3Predictor(overrides=dict(model=plan['sam'],device=plan['device'],
            imgsz=plan['sam_imgsz'],conf=plan['sam_conf'],verbose=False,half=False,compile=False,
            save=False))
        # Older SAM3 builders forward args.compile as a torch.compile mode.
        # False is a valid Ultralytics config value but an invalid PyTorch mode;
        # normalize AFTER config validation, before model construction.
        self.predictor.args.compile=None
        self.predictor.setup_model(verbose=False)
        self.model=self.predictor.model
        if not hasattr(self.model,'sam_mask_decoder') or not hasattr(self.model,'sam_prompt_encoder'):
            raise RuntimeError('Unsupported SAM3 path: expected interactive sam_mask_decoder/sam_prompt_encoder')
        self.model.float().eval()
        self.decoder=self.model.sam_mask_decoder
        if not all(hasattr(self.decoder,k) for k in ('conv_s0','conv_s1')):
            raise RuntimeError('Decoder API changed: raw high-resolution projection hooks unavailable')
        for p in self.model.parameters(): p.requires_grad_(False)
        for p in self.decoder.parameters(): p.requires_grad_(True)
        self.device=next(self.model.parameters()).device
        self.original={k:v.detach().cpu().clone() for k,v in self.decoder.state_dict().items()}
        self.input_shape=None

    def restore(self,state=None):
        self.decoder.load_state_dict(self.original if state is None else state,strict=True)
        self.model.eval()  # same single-mask / stability fallback policy during fitting and inference

    def extract(self,image,verify=True):
        """Capture BEFORE decoder conv_s0/conv_s1; both projections remain trainable."""
        p=self.predictor;p.reset_image();raw={};hooks=[]
        for key,module in [('s0',self.decoder.conv_s0),('s1',self.decoder.conv_s1)]:
            def capture(mod,args,key=key): raw[key]=args[0].detach().clone()
            hooks.append(module.register_forward_pre_hook(capture))
        try: p.set_image(str(image))
        finally:
            for hook in hooks: hook.remove()
        if set(raw)!={'s0','s1'} or not isinstance(p.features,dict):
            raise RuntimeError('Cannot capture raw features: this Ultralytics/SAM3 version differs from supported path')
        bgr=cv2.imread(str(image))
        if bgr is None: raise FileNotFoundError(image)
        h,w=bgr.shape[:2]
        # clone outside inference_mode: trainable conv backward may save these tensors.
        features={'image_embed':p.features['image_embed'].detach().cpu().clone(),
                  'raw_high_res':[raw['s0'].cpu().clone(),raw['s1'].cpu().clone()],
                  'input_shape':list(p.imgsz),'height':h,'width':w}
        if verify:
            probe=np.asarray([[0.,0.,float(w-1),float(h-1)]],np.float32)
            with torch.no_grad():
                points,labels,masks=p._prepare_prompts(tuple(p.imgsz),(h,w),bboxes=probe.copy())
                expected,escore=p._inference_features(p.features,points,labels,masks,False)
                actual,ascore=self.decode(self.to_device(features),probe)
            if not torch.allclose(expected.float(),actual[:,0].float(),atol=1e-4,rtol=1e-4) or not torch.allclose(escore.float(),ascore[:,0].float(),atol=1e-5,rtol=1e-4):
                raise RuntimeError('Raw-feature replay differs from official interactive forward; stop before training')
        p.reset_image()
        return features

    def to_device(self,features):
        return dict(features,image_embed=features['image_embed'].to(self.device,dtype=torch.float32),
                    raw_high_res=[x.to(self.device,dtype=torch.float32) for x in features['raw_high_res']])

    @staticmethod
    def prompt_boxes(boxes,h,w):
        # Exact legacy BOX_PADDING=0 clipping; exported detector boxes are untouched.
        boxes=np.asarray(boxes,np.float32).copy().reshape(-1,4)
        boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w-1)
        boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h-1)
        return boxes

    def decode(self,features,boxes):
        p=self.predictor
        shape=tuple(features['input_shape'])
        if self.input_shape!=shape:
            self.model.set_imgsz(list(shape));p.imgsz=list(shape);self.input_shape=shape
        # _prepare_prompts reads torch_dtype and segment_all; no image GT is involved.
        p.segment_all=False
        with torch.no_grad():
            points,labels,masks=p._prepare_prompts(tuple(features['input_shape']),
                (features['height'],features['width']),
                bboxes=self.prompt_boxes(boxes,features['height'],features['width']))
            sparse,dense=self.model.sam_prompt_encoder(points=(points,labels),boxes=None,masks=None)
            pe=self.model.sam_prompt_encoder.get_dense_pe()
        high=features.get('projected_high_res')
        if high is None:
            high=[self.decoder.conv_s0(features['raw_high_res'][0]),
                  self.decoder.conv_s1(features['raw_high_res'][1])]
        output=self.decoder(image_embeddings=features['image_embed'],image_pe=pe,
            sparse_prompt_embeddings=sparse,dense_prompt_embeddings=dense,
            multimask_output=False,repeat_image=len(boxes)>1,high_res_features=high)
        masks,scores=output[:2]
        if masks.shape[:2]!=(len(boxes),1): raise RuntimeError(f'Expected one mask per box, got {masks.shape}')
        return masks,scores

    def native_logits(self,logits,features):
        from ultralytics.utils import ops
        # Same spatial conversion and threshold as official interactive postprocess.
        masks=ops.scale_masks(logits[:,0][None].float(),
                              (features['height'],features['width']),padding=False)[0]
        return masks[:,None]

    def native(self,logits,scores,features,apply_quality_gate=True):
        masks=self.native_logits(logits,features)[:,0]
        masks=masks>float(self.model.mask_threshold)
        # Preserve candidate indexing: rejected SAM masks become empty, never shift later boxes.
        if apply_quality_gate:
            masks[scores[:,0]<=self.plan['sam_conf']]=False
        return masks.detach().cpu().numpy()

    @torch.no_grad()
    def predict(self,features,boxes,batch=None):
        return self.predict_details(features,boxes,batch)[0]

    @torch.no_grad()
    def predict_details(self,features,boxes,batch=None,raw=False):
        batch=batch or self.plan['prompt_batch'];f=self.to_device(features);result=[]
        qualities=[]
        self.model.eval()
        # Inference projections are shared by all prompt batches on this image.
        # Training never caches these trainable projections across optimizer steps.
        f['projected_high_res']=[self.decoder.conv_s0(f['raw_high_res'][0]),
                                 self.decoder.conv_s1(f['raw_high_res'][1])]
        for start in range(0,len(boxes),batch):
            logits,scores=self.decode(f,boxes[start:start+batch])
            result.extend(self.native(logits,scores,f,apply_quality_gate=not raw))
            q=scores[:,0].float()
            qualities.extend((q if raw else q.clamp(0,1)).cpu().numpy())
        return result,np.asarray(qualities,np.float32)

    def cold_parity(self,image,box):
        """One prompt per call avoids the old dropped-mask indexing ambiguity."""
        self.restore();p=self.predictor;p.reset_image()
        bgr=cv2.imread(str(image));h,w=bgr.shape[:2]
        prompt=self.prompt_boxes(np.asarray(box,np.float32)[None],h,w)
        ref=p(source=str(image),bboxes=prompt.tolist(),stream=False)[0]
        expected=np.zeros((h,w),bool) if ref.masks is None or len(ref.masks.data)==0 else ref.masks.data[0].cpu().numpy().astype(bool)
        if expected.shape!=(h,w): raise RuntimeError('Official replay did not return a native-resolution mask')
        f=self.extract(image);actual=self.predict(f,np.asarray(box,np.float32)[None],batch=1)[0]
        if not np.array_equal(expected,actual):
            union=np.logical_or(expected,actual).sum();intersection=np.logical_and(expected,actual).sum()
            raise RuntimeError(f'Official/native baseline replay mismatch: IoU={intersection/max(union,1):.6f}; '
                               'do not bypass. Check installed Ultralytics and SAM settings.')
        return f


def segmentation_loss(logits,targets,background_weight=.25):
    targets=targets.to(logits.dtype)
    bce=F.binary_cross_entropy_with_logits(logits,targets,reduction='none').mean((1,2,3))
    prob=logits.sigmoid();inter=(prob*targets).sum((1,2,3))
    dice=1-(2*inter+1)/(prob.sum((1,2,3))+targets.sum((1,2,3))+1)
    positive=targets.sum((1,2,3))>0
    # Empty-target Dice is intentionally excluded; BCE learns absence.
    weights=torch.where(positive,torch.ones_like(bce),torch.full_like(bce,background_weight))
    return ((bce+positive*dice)*weights).sum()/weights.sum().clamp_min(1e-6)
