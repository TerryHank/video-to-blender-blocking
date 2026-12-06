"""Associate independent YOLO position observations with first-generation pose tracks."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter


def match_people(pose_boxes, people):
    if not len(pose_boxes) or not people:
        return {}
    boxes = np.array([p['box'] for p in people])
    corners = np.maximum(pose_boxes[:, None, :2], boxes[None, :, :2])
    overlaps = np.prod((np.minimum(pose_boxes[:, None, 2:], boxes[None, :, 2:])-corners).clip(0),axis=2)
    area = np.prod(pose_boxes[:, 2:]-pose_boxes[:, :2],axis=1)
    other = np.prod(boxes[:, 2:]-boxes[:, :2],axis=1)
    iou = overlaps/np.maximum(1.,area[:,None]+other[None,:]-overlaps)
    poses, detected = linear_sum_assignment(1-iou)
    return {int(i):people[j] for i,j in zip(poses,detected) if iou[i,j] >= .43 and people[j]['score'] >= .31}


def observed_contact(person, pose_box, ankles_valid, pixel, height):
    """Return a source contact candidate, leaving the original ankle estimate as a fallback."""
    if person is None:
        return None, 'pose'
    x1,y1,x2,y2 = person['box']
    h = y2-y1
    if y2 >= height-3 or h < 35:
        return None, 'pose'
    if person['foot'] is not None:
        x,y = person['foot']
        ankle = np.array([x,y-.045*h])
        method = 'mask'
    else:
        ankle = np.array([(x1+x2)*.5,y2-.067*h])
        method = 'box'
    # Occluded legs or a box matched to a different player may describe a different depth.
    delta = ankle-np.asarray(pixel)
    if abs(delta[0])>.42*(pose_box[2]-pose_box[0]) or abs(delta[1])>.19*h:
        return None, 'pose'
    if method == 'mask':
        weight = .43 if ankles_valid else .65
    else:
        weight = .23 if ankles_valid else .51
    return np.asarray(pixel)+weight*delta, method


def smooth_movement(world, valid):
    """Damp single-frame planar outliers within each contiguous track segment."""
    edges = np.r_[0,np.flatnonzero(valid[:-1]!=valid[1:])+1,len(valid)]
    for a,b in zip(edges,edges[1:]):
        if not valid[a] or b-a < 5:
            continue
        joints = world[a:b]
        root = joints[:,[11,12],:2].mean(axis=1)
        clean = median_filter(root,size=(5,1),mode='nearest')
        spike = root-clean
        length = np.linalg.norm(spike,axis=1)
        clean += spike*np.minimum(1.,.085/np.maximum(length,1.e-6))[:,None]
        filtered = savgol_filter(clean,min(9,len(root) if len(root)%2 else len(root)-1),2,axis=0,mode='interp')
        step = filtered-root
        norm = np.linalg.norm(step,axis=1)
        step *= np.minimum(1.,.25/np.maximum(norm,1.e-6))[:,None]
        joints[:,:,:2] += step[:,None,:]
    return world

