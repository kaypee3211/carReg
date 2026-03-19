import torch
import torchvision        
import torchvision.transforms as transforms
from torchvision import datasets
from pycocotools.coco import COCO
import os
from shutil import copyfile
from torchvision.transforms import ToTensor
import torch.nn  as nn


#learning base
annotations_path = 'images/annotations_trainval2017/annotations/instances_train2017.json'
dataDir = 'images/train2017'
output_dir = 'images/cars'

coco = COCO(annotations_path)
carID = coco.getCatIds(catNms=['car'])
imgsId = coco.getImgIds(catIds=carID)
images = coco.loadImgs(imgsId)
os.makedirs(output_dir, exist_ok=True)

for i in images[:2000]:
    src =os.path.join(dataDir, i['file_name'])
    dst = os.path.join(output_dir, i['file_name'])
    copyfile(src, dst)

#recognition
dataset = torchvision.datasets.CocoDetection(root='images/train2017',annFile='images/annotations_trainval2017/annotations/instances_train2017.json',transform=None,target_transform=None,transforms=None)
#-> image and target(object on img)

loader = torch.utils.data.DataLoader(dataset,batch_size=1,persistent_workers=True)
#iter

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
#model to detect objects

img, target = dataset[i] #image and annotations
cars = [obj for obj in target if obj['category_id'] == 3] #only cars
box = []
for i in cars:
    x,y,w,h = i['bbox']
    x2 = x + w
    y2 = y + h
    box.append([x,y,x2,y2])


#labels
labels = [1] * len(box)
boxes = torch.tensor(box,dtype=torch.float32)
labels = torch.tensor(labels, dtype=torch.int64)
target = {
    'boxes' : boxes,
    'labels': labels
}
img = ToTensor()(img)
loss_dict = model([img], [target])
loss = sum(loss_dict.values())
print(loss)


