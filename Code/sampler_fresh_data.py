"""Same small/rare-object crop selection, retaining YOLO-World text augmentation."""
from copy import deepcopy
import math
import random
import cv2
import numpy as np
from ultralytics.data.dataset import YOLOMultiModalDataset
from small_object_sampler import balanced_window


def crop_labels(boxes,classes,window,width,height):
    x,y,x1,y1=window;b=np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
    b*=np.array([width,height,width,height],dtype=np.float32)
    lo=np.maximum(b[:,:2]-b[:,2:]/2,[x,y]);hi=np.minimum(b[:,:2]+b[:,2:]/2,[x1,y1])
    keep=(hi>lo).all(1);lo=lo[keep]-[x,y];hi=hi[keep]-[x,y]
    result=np.concatenate(((lo+hi)/2,hi-lo),1)/[x1-x,y1-y,x1-x,y1-y]
    return result.astype(np.float32),np.asarray(classes)[keep].copy()


class FreshSamplerDataset(YOLOMultiModalDataset):
    crop_probability=.5
    class_weights=[1.]*10

    def get_image_and_label(self,index):
        if not self.augment or random.random()>=self.crop_probability:
            return super().get_image_and_label(index)
        label=deepcopy(self.labels[index]);image=cv2.imread(label['im_file'])
        if image is None:raise FileNotFoundError(label['im_file'])
        # Crop loading bypasses BaseDataset.load_image, which normally seeds
        # Mosaic's rolling index buffer. Preserve that bookkeeping even when
        # the very first source image is cropped. Never cache a crop as the
        # original full image.
        if index not in self.buffer:
            self.buffer.append(index)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                old=self.buffer.pop(0)
                if self.cache!='ram':self.ims[old],self.im_hw0[old],self.im_hw[old]=None,None,None
        h,w=image.shape[:2];side=random.choice((768,1024))
        window,_=balanced_window(label['bboxes'],label['cls'],w,h,side,self.class_weights)
        x,y,x1,y1=window;b,classes=crop_labels(label['bboxes'],label['cls'],window,w,h)
        cropped=image[y:y1,x:x1].copy();ch,cw=cropped.shape[:2]
        # Match BaseDataset.load_image's max-side resize BEFORE Mosaic. Native
        # 768px patches must not be placed unscaled into a 1536px mosaic cell.
        ratio=self.imgsz/max(ch,cw);rh,rw=min(math.ceil(ch*ratio),self.imgsz),min(math.ceil(cw*ratio),self.imgsz)
        if (ch,cw)!=(rh,rw):cropped=cv2.resize(cropped,(rw,rh),interpolation=cv2.INTER_LINEAR)
        label.update(bboxes=b,cls=classes,img=cropped,ori_shape=(ch,cw),
            resized_shape=(rh,rw),ratio_pad=(rh/ch,rw/cw))
        label.pop('shape',None)
        return self.update_labels_info(label)
