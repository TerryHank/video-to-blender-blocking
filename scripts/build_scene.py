import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HALF=47*.3048
SIDE=25*.3048
FOUL=HALF-19*.3048
LANE=8*.3048
RIM=HALF-5.25*.3048
UP=Vector((0,0,1))

def collection(name):
    group=bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(group)
    return group

def material(name, gray):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(gray,gray,gray,1)
    return mat

def mesh(name, verts, faces, group, materials, indices=None, smooth=False):
    data=bpy.data.meshes.new(name)
    data.from_pydata(verts,[],faces)
    data.update()
    for mat in materials:
        data.materials.append(mat)
    for i, face in enumerate(data.polygons):
        face.use_smooth=smooth
        if indices is not None:
            face.material_index=indices[i]
    obj=bpy.data.objects.new(name,data)
    group.objects.link(obj)
    return obj

def cube(name, center, size, group, mat):
    x,y,z=size
    verts=[(i*x/2,j*y/2,k*z/2) for i,j,k in
           [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    faces=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    obj=mesh(name,verts,faces,group,[mat])
    obj.location=center
    return obj

def curve(name, pts, radius, group, mat, closed=False):
    data=bpy.data.curves.new(name,'CURVE')
    data.dimensions='3D'
    data.bevel_depth=radius
    data.bevel_resolution=1
    data.use_fill_caps=True
    spline=data.splines.new('POLY')
    spline.points.add(len(pts)-1)
    for point,coord in zip(spline.points,pts):
        point.co=(*coord,1)
    spline.use_cyclic_u=closed
    data.materials.append(mat)
    obj=bpy.data.objects.new(name,data)
    group.objects.link(obj)
    return obj

def arc(x,y,z,r,a=0,b=math.tau,count=81):
    return [(x+r*math.cos(t),y+r*math.sin(t),z) for t in np.linspace(a,b,count)]

def ellipsoid(center, scales, n=12, lat=8):
    x,y,z=center
    sx,sy,sz=scales
    verts=[(x,y,z-sz)]
    for j in range(1,lat):
        a=math.pi*j/lat
        for i in range(n):
            b=math.tau*i/n
            verts.append((x+sx*math.sin(a)*math.cos(b),y+sy*math.sin(a)*math.sin(b),z-sz*math.cos(a)))
    verts.append((x,y,z+sz))
    def idx(j,i):
        return 1+(j-1)*n+i%n
    faces=[]
    for i in range(n):
        faces.append((0,idx(1,i+1),idx(1,i)))
        for j in range(1,lat-1):
            faces.append((idx(j,i),idx(j,i+1),idx(j+1,i+1),idx(j+1,i)))
        faces.append((len(verts)-1,idx(lat-1,i),idx(lat-1,i+1)))
    return verts,faces

def append_shape(verts,faces,v,f):
    offset=len(verts)
    verts.extend(v)
    faces.extend(tuple(offset+i for i in face) for face in f)

def make_court():
    floor=material('Clay | hardwood', .69)
    paint=material('Clay | painted areas', .39)
    line=material('Clay | boundary lines',.86)
    arc_color=material('Clay | three-point line',.29)
    seats=material('Clay | seats and arena perimeter',.31)
    gate=material('Clay | hoop posts',.48)
    net=material('Clay | net',.90)
    c=collection('02 | Court and baskets')
    crowd=collection('03 | Stands')
    cube('Arena apron',(0,0,-.26),(39,26,.45),c,seats)
    cube('94 × 50 ft | court',(0,0,-.095),(2*HALF,2*SIDE,.19),c,floor)
    v=[(2.9*math.cos(t),2.9*math.sin(t),.003) for t in np.linspace(0,math.tau,80,endpoint=False)]
    mesh('Midcourt circular field',v,[tuple(range(len(v)))],c,[paint])
    curve('Sidelines and baselines',[(-HALF,-SIDE,.016),(HALF,-SIDE,.016),
          (HALF,SIDE,.016),(-HALF,SIDE,.016)],.019,c,line,True)
    curve('Center line',[(0,-SIDE,.018),(0,SIDE,.018)],.015,c,line)
    curve('Center circle',arc(0,0,.019,1.8288),.014,c,line,True)
    wing=3*.3048
    long_arc=23.75*.3048
    theta=math.asin((SIDE-wing)/long_arc)
    for s in (-1,1):
        t='Left' if s<0 else 'Right'
        points=[(s*FOUL,-LANE,.005),(s*HALF,-LANE,.005),(s*HALF,LANE,.005),(s*FOUL,LANE,.005)]
        mesh(t+' | painted key',points,[(0,1,2,3) if s==1 else (3,2,1,0)],c,[paint])
        curve(t+' | lane limits',[(s*HALF,-LANE,.019),(s*FOUL,-LANE,.019),
              (s*FOUL,LANE,.019),(s*HALF,LANE,.019)],.016,c,line)
        three=[(s*(RIM-long_arc*math.cos(a)),long_arc*math.sin(a),.018)
               for a in np.linspace(-theta,theta,85)]
        curve(t+' | three-point arc',[(s*HALF,three[0][1],.018)]+three+[(s*HALF,three[-1][1],.018)],.018,c,arc_color)
        curve(t+' | free-throw arc',
              [(s*(FOUL-1.8288*math.cos(a)),1.8288*math.sin(a),.019) for a in np.linspace(-math.pi/2,math.pi/2,35)],.014,c,line)
        for k in range(7):
            angles=np.linspace(-math.pi/2+k*math.pi/7,-math.pi/2+(k+.48)*math.pi/7,7)
            curve(t+' | dashed free-throw arc',[(s*(FOUL+1.8288*math.cos(a)),1.8288*math.sin(a),.018) for a in angles],.014,c,line)
        curve(t+' | restricted area',
              [(s*(RIM-1.2192*math.cos(a)),1.2192*math.sin(a),.02) for a in np.linspace(-math.pi/2,math.pi/2,40)],.014,c,line)
        board=s*(HALF-4*.3048)
        cube(t+' | transparent-board stand-in',(board,0,3.37),(.045,1.83,1.065),c,gate)
        curve(t+' | backboard square',[(board-s*.025,y,z) for y,z in
              [(-.3048,3.048),(.3048,3.048),(.3048,3.505),(-.3048,3.505)]],.014,c,line,True)
        curve(t+' | hoop',arc(s*RIM,0,3.048,.2286),.014,c,line,True)
        for k in range(12):
            a=k*math.tau/12
            for delta in (-.20,.20):
                curve(t+' | net strand',[(s*RIM+.225*math.cos(a),.225*math.sin(a),3.043),
                      (s*RIM+.142*math.cos(a+delta),.142*math.sin(a+delta),2.70)],.005,c,net)
        cube(t+' | support base',(s*(HALF+1.15),0,.45),(1.40,1.13,.90),c,gate)
        curve(t+' | support arm',[(s*(HALF+1.5),0,.63),(s*(HALF+.95),0,2.51),
              (s*(HALF+.24),0,3.64),(board,0,3.64)],.085,c,line)
    rng=random.Random(199)
    crowd_mats=[material('Clay | spectator '+str(i),.40+i*.065) for i in range(6)]
    for row in range(8):
        y=SIDE+1.24+row*.64
        z=.10+row*.35
        cube('Far stand tier',(0,y,z-.22),(34,.72,.44),crowd,seats)
        verts,faces,ids=[],[],[]
        near_y=-y
        if row<4:
            cube('Near stand tier',(0,near_y,z-.22),(34,.72,.44),crowd,seats)
        stations=[(v,y,z) for v in np.arange(-16.7,17.0,.53)]
        if row<4:
            stations += [(v,near_y,z) for v in np.arange(-16.7,17.0,.56)]
        stations += [(s*(HALF+2.0+row*.62),v,z) for s in (-1,1) for v in np.arange(-7.2,7.8,.60)]
        for x0,y0,z0 in stations:
            if rng.random()<.11:
                continue
            x=x0+rng.uniform(-.047,.047)
            y=y0+rng.uniform(-.043,.043)
            h=rng.uniform(.71,.94)
            for center, size, mat in [
                ((x,y,z0+.37*h),(.202,.15,.36*h),rng.randrange(6)),
                ((x,y,z0+.87*h),(.103,.106,.135*h),rng.randrange(2,6))]:
                v,f=ellipsoid(center,size,8,5)
                append_shape(verts,faces,v,f)
                ids.extend([mat]*len(f))
        mesh('Spectator row '+str(row+1),verts,faces,crowd,crowd_mats,ids,True)
    cube('Far scorer table',(0,SIDE+.66,.50),(11.3,.43,1.00),crowd,gate)

def action(owner,name):
    act=bpy.data.actions.new(name)
    anim=owner.animation_data_create()
    anim.action=act
    slot=act.slots.new(owner.id_type,owner.name)
    anim.action_slot=slot
    layer=act.layers.new('Capture')
    strip=layer.strips.new(type='KEYFRAME')
    return strip.channelbag(slot,ensure=True)

def animate(bag,path,frames,vals,mode='LINEAR'):
    vals=np.array(vals)
    if vals.ndim==1:
        vals=vals[:,None]
    for i in range(vals.shape[1]):
        fc=bag.fcurves.new(data_path=path,index=i)
        pts=fc.keyframe_points
        pts.add(len(frames))
        pts.foreach_set('co',np.column_stack([frames,vals[:,i]]).astype('f').ravel())
        for key in pts:
            key.interpolation=mode
        fc.update()

def visibility(bag,frames,last):
    visible=set(frames)
    keys=[1]
    states=[1. if 1 not in visible else 0.]
    for i in range(2,last+1):
        hidden=1. if i not in visible else 0.
        if hidden!=states[-1]:
            keys.append(i)
            states.append(hidden)
    for prop in ('hide_render','hide_viewport'):
        animate(bag,prop,keys,states,'CONSTANT')

def frame_rotation(p):
    rv=Vector(p[:3])
    return Quaternion(rv.normalized(),rv.length).to_matrix() if rv.length>1e-7 else Matrix.Identity(3)

def camera_build(data,group,last):
    lens=bpy.data.cameras.new('Broadcast zoom  |  36 mm sensor convention')
    lens.sensor_fit='HORIZONTAL'
    lens.sensor_width=36
    lens.clip_end=250.
    obj=bpy.data.objects.new('Broadcast camera | calibrated from source',lens)
    obj.location=data['center']
    obj.rotation_mode='QUATERNION'
    group.objects.link(obj)
    rots=[]
    for p in data['params']:
        q=(frame_rotation(p).transposed() @ Matrix.Diagonal((1,-1,-1))).to_quaternion()
        if rots and q.dot(rots[-1])<0:
            q.negate()
        rots.append(q)
    frames=np.arange(1,last+1)
    animate(action(obj,'Camera pan and tilt'),'rotation_quaternion',frames,[tuple(q) for q in rots])
    animate(action(lens,'Camera focal length'),'lens',frames,
            [math.exp(p[3])*36/data['size'][0] for p in data['params']])
    bpy.context.scene.camera=obj
    return obj

def rig_specs():
    order=[
        ('Torso',(0,0,0),(0,0,.55),.245,.124,0),
        ('Pelvis',(0,0,-.15),(0,0,.13),.181,.121,0),
        ('Neck',(0,0,.51),(0,0,.66),.074,.074,1),
        ('Head',(0,0,.60),(0,0,.87),.108,.112,1),
    ]
    for label, s in [('L',1),('R',-1)]:
        order.extend([
            ('UpperArm.'+label,(s*.22,0,.52),(s*.51,0,.52),.077,.078,1),
            ('LowerArm.'+label,(s*.51,0,.52),(s*.79,0,.52),.061,.059,1),
            ('Hand.'+label,(s*.79,0,.52),(s*.93,0,.52),.061,.046,1),
            ('Thigh.'+label,(s*.132,0,.015),(s*.148,0,-.43),.101,.106,0),
            ('Shin.'+label,(s*.148,0,-.43),(s*.157,0,-.87),.070,.078,1),
            ('Shoe.'+label,(s*.157,.08,-.915),(s*.157,-.19,-.915),.076,.053,2),
        ])
    return order

def character(group, row, count, mats):
    name='Player track %02d' % row['id']
    rig=bpy.data.armatures.new(name)
    obj=bpy.data.objects.new(name,rig)
    group.objects.link(obj)
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    obj.show_in_front=True
    rig.display_type='STICK'
    bpy.ops.object.mode_set(mode='EDIT')
    root=rig.edit_bones.new('Root')
    root.head=(0,0,0)
    root.tail=(0,0,.2)
    root.use_deform=False
    specs=rig_specs()
    for label,a,b,_,_,_ in specs:
        bone=rig.edit_bones.new(label)
        bone.head=a
        bone.tail=b
        bone.parent=root
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.select_set(False)
    verts,faces,mids=[],[],[]
    weights={}
    for label,_,_,sx,sz,mid in specs:
        bone=rig.bones[label]
        depth=bone.length
        factor=1.0 if label.startswith(('Head','Shoe','Hand')) else 1.17
        v,f=ellipsoid((0,depth*.50,0),(sx,depth*.50*factor,sz))
        if label=='Torso':
            v=[(x*(.72+.29*min(1,max(0,y/depth))),y,z) for x,y,z in v]
        weights[label]=list(range(len(verts),len(verts)+len(v)))
        append_shape(verts,faces,[tuple(bone.matrix_local@Vector(p)) for p in v],f)
        mids.extend([mid]*len(f))
    body=mesh(name+' | skinned clay',verts,faces,group,mats,mids,True)
    body.parent=obj
    armor=body.modifiers.new('Editable segment skinning','ARMATURE')
    armor.object=obj
    for label,indices in weights.items():
        body.vertex_groups.new(name=label).add(indices,1.,'REPLACE')

    frames=np.asarray(row['frames'])+1
    starts={label:[] for label,*_ in specs}
    rots={label:[] for label,*_ in specs}
    scales={label:[] for label,*_ in specs}
    roots=[]
    for j in row['joints']:
        pt=list(map(Vector,j))
        hip=(pt[11]+pt[12])*.5
        shoulder=(pt[5]+pt[6])*.5
        head=(pt[0]+pt[1]+pt[2]+pt[3]+pt[4])*.2
        across=(pt[5]-pt[6])+(pt[11]-pt[12])*.4
        across.z=0
        if across.length<.07:
            across=Vector((1,0,0))
        front=across.normalized().cross(UP)
        body_up=(shoulder-hip).normalized()
        roots.append(tuple(hip))
        destinations={
            'Torso':(hip-body_up*.05, shoulder+body_up*.058),
            'Pelvis':(hip-body_up*.15,hip+body_up*.12),
            'Neck':(shoulder,head),
            'Head':(head-body_up*.105,head+body_up*.147)
        }
        for side,k in [('L',0),('R',1)]:
            a,b,h=pt[5+k],pt[7+k],pt[9+k]
            v=(h-b).normalized()
            knee,ankle=pt[13+k],pt[15+k]
            shoe=Vector((ankle.x,ankle.y,max(.078,ankle.z-.054)))
            destinations.update({
                'UpperArm.'+side:(a,b),'LowerArm.'+side:(b,h),'Hand.'+side:(h-v*.025,h+v*.118),
                'Thigh.'+side:(pt[11+k],knee),'Shin.'+side:(knee,ankle),
                'Shoe.'+side:(shoe-front*.083,shoe+front*.183)})
        for label,(a,b) in destinations.items():
            bone=rig.bones[label]
            d=b-a
            axis=d.normalized() if d.length>.01 else UP
            x=across - axis*across.dot(axis)
            if label.startswith(('Torso','Pelvis','Neck','Head','Shoe')) and x.length>.03:
                x.normalize()
                z=x.cross(axis)
                world=Matrix((x,axis,z)).transposed().to_quaternion()
            else:
                rest=bone.matrix_local.to_quaternion()
                world=(rest@Vector((0,1,0))).rotation_difference(axis)@rest
            q=bone.matrix_local.to_quaternion().inverted()@world
            if rots[label] and q.dot(rots[label][-1])<0:
                q.negate()
            starts[label].append(tuple(bone.matrix_local.inverted()@(a-hip)))
            rots[label].append(q)
            scales[label].append([1,max(.17,min(1.95,d.length/bone.length)),1])
    bag=action(obj,name+' | root and joint motion')
    animate(bag,'location',frames,roots)
    for label,*_ in specs:
        pb=obj.pose.bones[label]
        pb.rotation_mode='QUATERNION'
        path=pb.path_from_id()
        animate(bag,path+'.location',frames,starts[label])
        animate(bag,path+'.rotation_quaternion',frames,[tuple(q) for q in rots[label]])
        animate(bag,path+'.scale',frames,scales[label])
    visibility(bag,frames,count)
    visibility(action(body,name+' | track visibility'),frames,count)
    obj['Observed frames']=row['source_frames']
    obj['Depth method']='Joint rays lifted at approximated support depth'
    obj['Track fragments']='Identity may split at exits and long occlusions'

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('camera')
    cli.add_argument('tracks')
    cli.add_argument('output')
    cli.add_argument('render_path')
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:])
    with open(args.camera,encoding='utf-8') as f:
        cam=json.load(f)
    with open(args.tracks,encoding='utf-8') as f:
        tracks=json.load(f)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.name='Basketball | source-based clay reconstruction'
    scene.unit_settings.system='METRIC'
    scene.frame_start=1
    count=len(cam['params'])
    scene.frame_end=count
    fps=float(cam['fps'])
    scene.render.fps=round(fps)
    scene.render.fps_base=round(fps)/fps
    scene.render.resolution_x,scene.render.resolution_y=cam['size']
    scene.render.resolution_percentage=75
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.render_aa='FXAA'
    scene.display.shading.light='STUDIO'
    scene.display.shading.color_type='MATERIAL'
    scene.display.shading.show_shadows=True
    scene.display.shading.shadow_intensity=.26
    scene.display.light_direction=(.25,.32,.91)
    scene.display.shading.show_cavity=True
    scene.display.shading.cavity_type='BOTH'
    scene.display.shading.curvature_ridge_factor=1.05
    scene.display.shading.curvature_valley_factor=.75
    scene.display.shading.show_specular_highlight=False
    scene.display.shading.background_type='WORLD'
    scene.world=bpy.data.worlds.new('Arena background')
    scene.world.color=(.15,.15,.15)
    scene.view_settings.view_transform='Standard'
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.compression=16
    scene.render.filepath=args.render_path
    cam_group=collection('01 | Animated camera')
    camera_build(cam,cam_group,count)
    make_court()
    player_group=collection('04 | Editable actor rigs')
    shoes=material('Clay | shoes',.74)
    skin=material('Clay | body',.69)
    jerseys=[material('Clay | dark jersey',.39),material('Clay | light jersey',.80)]
    for i,row in enumerate(tracks['figures'],1):
        character(player_group,row,count,[jerseys[int(row['jersey']>119)],skin,shoes])
    if tracks['ball']:
        balls=collection('05 | Ball')
        v,f=ellipsoid((0,0,0),(.121,.121,.121),24,16)
        ball=mesh('Basketball | detected and interpolated',v,f,balls,[material('Clay | ball',.26)],smooth=True)
        rows=np.array(tracks['ball'])
        frames=rows[:,0].astype(int)+1
        bag=action(ball,'Basketball motion')
        animate(bag,'location',frames,rows[:,1:4])
        visibility(bag,frames,count)
        ball['Candidate or manually marked frames']=tracks['report']['ball_observed']
        ball['Short gap interpolation']=tracks['report']['ball_visible']-tracks['report']['ball_observed']
    source=bpy.data.texts.new('Reconstruction notes')
    source.write(f'Input: Original basketball video only. Blender frames 1..{count} map to source indices 0..{count-1}.\n'
                 'Static court dimensions: NBA template. Camera fitted to original frame markings and optical flow.\n'
                 'The actors are skinned articulated proxies, with independently editable pose channels.\n'
                 'Unobserved joint depth and portions of the ball motion are estimates.\n'
                 +json.dumps(dict(camera=cam['report'],tracks=tracks['report']),indent=2))
    scene.frame_set(1)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type=='VIEW_3D':
                area.spaces.active.region_3d.view_perspective='CAMERA'
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=args.output)
    print('SAVED',count,len(tracks['figures']),flush=True)

if __name__=='__main__':
    main()
