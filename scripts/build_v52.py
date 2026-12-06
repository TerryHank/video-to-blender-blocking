import sys,json,math
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix,Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
import court_editable_actors as actors

w,out=map(Path,sys.argv[sys.argv.index("--")+1:sys.argv.index("--")+3])
meta=json.loads((w/"scene.json").read_text(encoding="utf-8"))
N=meta["frames"]
source=json.loads((w/"final_camera.json").read_text(encoding="utf-8"))
motion=json.loads((w/"motion.json").read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.name='篮球 · Skill v5.2'
scene['skill_version']='5.2'
scene["方法"]="只用原片观测，求一台转播机位。球场结构、球员分件和篮球均独立编辑。"
scene["篮球可见覆盖"]=motion["report"]["ball_supported_frames"]
scene["相机拟合说明"]="原片静态光流、油漆区与篮圈联合标定固定光心，逐帧恢复摇移和变焦。"
scene.render.engine="BLENDER_WORKBENCH"
scene.render.fps=round(meta["fps"][0]/meta["fps"][1])
scene.render.fps_base=scene.render.fps*meta["fps"][1]/meta["fps"][0]
scene.render.resolution_x=meta["render_width"];scene.render.resolution_y=meta["render_height"]
scene.render.resolution_percentage=100
scene.render.image_settings.media_type="VIDEO"
scene.render.image_settings.file_format="FFMPEG"
scene.render.ffmpeg.format="MPEG4"
scene.render.ffmpeg.codec="H264"
scene.render.ffmpeg.constant_rate_factor="HIGH"
scene.render.ffmpeg.ffmpeg_preset="REALTIME"
scene.render.filepath=str(w/"native-")
scene.frame_start,scene.frame_end=1,N
scene.unit_settings.system="METRIC"
scene.world=bpy.data.worlds.new("球馆中性环境")
scene.world.color=(.24,.24,.25)
scene.view_settings.view_transform="Standard"
scene.display.render_aa="5"
sd=scene.display.shading
sd.light="STUDIO";sd.color_type="MATERIAL";sd.show_specular_highlight=False
sd.show_shadows=False;sd.show_cavity=True;sd.cavity_type="WORLD"
sd.cavity_ridge_factor=.6;sd.cavity_valley_factor=.4
def collection(name):
    c=bpy.data.collections.new(name)
    scene.collection.children.link(c);return c
court=collection("01 · 场地与标线")
fixtures=collection("02 · 篮架、替补区和看台")
players=collection("03 · 球员轨迹与关节代理")
ball_coll=collection("04 · 篮球")
cameras=collection("00 · 转播相机")
def mat(name,s):
    col=tuple(((v+.055)/1.055)**2.4 if v>.04045 else v/12.92 for v in s)+(1,)
    m=bpy.data.materials.new(name);m.diffuse_color=col
    node=next(n for n in m.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
    node.inputs["Base Color"].default_value=col
    node.inputs["Roughness"].default_value=.8
    return m
floor=mat("场地 · 暖灰",(.90,.895,.884))
paint=mat("油漆区 · 冷灰",(.79,.805,.818))
margin=mat("边界外围 · 灰",(.60,.62,.65))
lined=mat("场线 · 暗灰",(.38,.41,.43))
bright=mat("场线 · 白",(.88,.88,.88))
platform=mat("看台 · 深灰",(.56,.57,.59))
trim=mat("看台 · 中灰",(.63,.64,.655))
goal=mat("篮架 · 白",(.75,.76,.78))
back=mat("篮板 · 浅蓝灰",(.62,.69,.74))
metal=mat("篮圈",(.63,.32,.19))
ballmat=mat("篮球 · 土橙",(.63,.61,.60))
red=mat("客队 · 角色红",(.865,.855,.837))
blue=mat("主队 · 角色蓝",(.725,.75,.78))
line_red=mat("客队辅色",(.80,.80,.81))
line_blue=mat("主队辅色",(.82,.83,.84))
socks=mat("鞋袜中性",(.74,.76,.79))
def basic(name,data,coll,m=None,parent=None):
    obj=bpy.data.objects.new(name,data);coll.objects.link(obj);obj.parent=parent
    if m and data: obj.data.materials.append(m)
    return obj
def primitive_make(fn,name,coll,m,parent=None,**kw):
    fn(**kw)
    obj=bpy.context.object
    for c in list(obj.users_collection):c.objects.unlink(obj)
    coll.objects.link(obj);obj.name=name;obj.parent=parent;obj.data.materials.append(m)
    return obj
def cube(name,loc,dims,m,coll=court):
    o=primitive_make(bpy.ops.mesh.primitive_cube_add,name,coll,m,location=loc,size=1)
    for v in o.data.vertices:
        v.co.x*=dims[0];v.co.y*=dims[1];v.co.z*=dims[2]
    return o
def path(name,xyz,radius,m,coll=court,cyclic=False):
    cr=bpy.data.curves.new(name,"CURVE")
    cr.dimensions="3D";cr.bevel_depth=radius;cr.bevel_resolution=0;cr.resolution_u=1
    line=cr.splines.new("POLY");line.points.add(len(xyz)-1)
    for el,co in zip(line.points,xyz):el.co=(*co,1.)
    line.use_cyclic_u=cyclic
    return basic(name,cr,coll,m)
def line(name,xy,m=lined,w=.022,z=.014,cyclic=False):
    return path(name,[(x,y,z) for x,y in xy],w,m,court,cyclic)
def circle(name,cx,cy,rad,m,a=0,b=math.tau,n=72,z=.014):
    seq=[(cx+rad*math.cos(k),cy+rad*math.sin(k)) for k in np.linspace(a,b,n,endpoint=True)]
    return line(name,seq,m,z=z)

L,B,half,lane=[source[k] for k in ("L","B","lane_half","lane_length")]
cube("场地基底",(0,0,-.16),(L+5,B+5,.28),margin)
cube("球场地板",(0,0,-.038),(L,B,.068),floor)
line("场地外线",[(-L/2,-B/2),(L/2,-B/2),(L/2,B/2),(-L/2,B/2)],bright,cyclic=True)
line("中线",[(0,-B/2),(0,B/2)],bright)
circle("中圈",0,0,6*.3048,lined)
for sign,label in ((-1,"左"),(1,"右")):
    edge=sign*L/2; inner=sign*(L/2-lane)
    cx=sign*(L/2-1.575)
    cube(label+"油漆区",((edge+inner)/2,0,.0005),(abs(edge-inner),2*half,.012),paint)
    line(label+"禁区边线",[(edge,-half),(inner,-half),(inner,half),(edge,half)],bright,z=.018)
    circle(label+"罚球圈",inner,0,6*.3048,bright,z=.018)
    ang=math.asin(22*.3048/(23.75*.3048))
    if sign==1:
        a,b=math.pi-ang,math.pi+ang
    else:
        a,b=-ang,ang
    arc=[(cx+23.75*.3048*math.cos(t),23.75*.3048*math.sin(t)) for t in np.linspace(a,b,135)]
    line(label+"三分弧",[(edge,arc[0][1]),*arc,(edge,arc[-1][1])],lined)
    theta=math.pi/2
    circle(label+"合理冲撞区",cx,0,4*.3048,bright,(theta if sign==1 else -theta),(theta+math.pi if sign==1 else theta),z=.019)
    bx=sign*(L/2-1.22)
    cube(label+"底座", (sign*(L/2+1.58),0,.40),(.86,1.19,.80),platform,fixtures)
    path(label+"支撑臂",[(sign*(L/2+1.56),0,.47),(sign*(L/2+1.48),0,2.49),
         (sign*(L/2+.7),0,3.49),(bx,0,3.47)],.098,goal,fixtures)
    for zz in (2.89,3.958):
        path(label+"篮板横边",[(bx,-.9145,zz),(bx,.9145,zz)],.020,goal,fixtures)
    for yy in (-.9145,.9145):
        path(label+"篮板竖边",[(bx,yy,2.89),(bx,yy,3.958)],.017,goal,fixtures)
    path(label+"篮板瞄准框",[(bx,-.3048,3.04),(bx,-.3048,3.50),(bx,.3048,3.50),(bx,.3048,3.04)],.013,goal,fixtures,True)
    z=3.048
    rim=[(cx+.229*math.cos(t),.229*math.sin(t),z) for t in np.linspace(0,math.tau,48,endpoint=False)]
    path(label+"篮圈",rim,.014,metal,fixtures,True)
    for t in np.linspace(0,math.tau,12,endpoint=False):
        path(label+"球网",[(cx+.226*math.cos(t),.226*math.sin(t),z-.012),
                            (cx+.141*math.cos(t+.23),.141*math.sin(t+.23),z-.37)],.007,bright,fixtures)
for row in range(14):
    cube(f"远侧看台层 {row+1}",(0,B/2+2.7+row*.76,.15+row*.29),(L+5,.78,.34),trim if row%2==1 else platform,fixtures)
for x in np.arange(-L/2+1,L/2-1,2.1):
    cube("边线广告板代理",(float(x),B/2+1.1,.36),(2.07,.10,.59),platform,fixtures)
for row in range(5):
    cube(f"近侧看台层 {row+1}",(0,-(B/2+1.33+row*.8),.10+row*.26),(L+4,.8,.38),platform,fixtures)

def key(obj,prop,value,f):
    setattr(obj,prop,value)
    obj.keyframe_insert(data_path=prop,frame=f)
cam_data=bpy.data.cameras.new("广播变焦")
camera=basic("广播相机 · 一个连续机位",cam_data,cameras)
scene.camera=camera
cam_data.sensor_fit="HORIZONTAL";cam_data.sensor_width=36
cam_data.clip_start=.15;cam_data.clip_end=180.
camera.rotation_mode="QUATERNION"
basis=np.diag([1,-1,-1])
prev=None
for at in source["tracks"]:
    R=np.array(at["R"]);t=np.array(at["t"])
    M=np.eye(4);M[:3,:3]=R.T@basis;M[:3,3]=-R.T@t
    f=at["frame"]+1
    camera.matrix_world=Matrix(M)
    if prev is not None:camera.rotation_quaternion.make_compatible(prev)
    prev=camera.rotation_quaternion.copy()
    camera.keyframe_insert(data_path="location",frame=f)
    camera.keyframe_insert(data_path="rotation_quaternion",frame=f)
    key(cam_data,"lens",at["f"]/640*36,f)
scene.timeline_markers.new("广播原片连续镜头",frame=1).camera=camera

crowd=collection("05 · 看台群组代理")
crowd_tones=[mat(f"观众石膏 {i}",(.51+i*.044,.525+i*.041,.54+i*.036)) for i in range(8)]
side=[(x,B/2+2.7+j*.76,.33+j*.29,0) for j in range(14)
      for x in np.arange(-L/2-1.8,L/2+1.8,.495) if not (-.68<x<.68)]
actors.crowd_mesh("远侧看台人群",side,crowd,crowd_tones)
for sign,label in ((-1,"左"),(1,"右")):
    ends=[]
    for j in range(8):
        x=sign*(L/2+3.1+j*.69)
        cube(label+f"侧看台台阶 {j+1}",(x,.5,.065+j*.30),(.73,B+2.5,.31),platform,fixtures)
        ends.extend([(x,y,.34+j*.30,-sign) for y in np.arange(-B/2-1.08,B/2+1.35,.505) if abs(y)>1.30])
    actors.crowd_mesh(label+"侧人群",ends,crowd,crowd_tones)
near=[(x,-B/2-1.46-j*.82,.26+j*.26,2) for j in range(5)
      for x in np.arange(-L/2-1,L/2+1,.52)]
actors.crowd_mesh("前景人群",near,crowd,crowd_tones)
staff=mat("临时边线角色 · 灰",(.65,.66,.67))
for actor in motion["people"]:
    jersey=red if actor["team"]=="light" else blue if actor["team"]=="dark" else staff
    actors.player(scene,players,actor,(jersey,bright,socks))
def ell(name,m,parent,coll=players):
    ob=primitive_make(bpy.ops.mesh.primitive_uv_sphere_add,name,coll,m,parent,segments=16,ring_count=10)
    for face in ob.data.polygons:face.use_smooth=True
    return ob
def visibility(ob,show,f):
    key(ob,"hide_render",not show,f);key(ob,"hide_viewport",not show,f)
ball=ell("篮球 · 有独立观测时可见",ballmat,None,ball_coll);ball.scale=(.122,.122,.122)
ball["证据不足的无观测段"]="保留缺失。"
visibility(ball,False,0)
for s in motion["ball"]:
    f=s["frames"]
    visibility(ball,True,f[0]+1)
    visibility(ball,False,f[-1]+2)
    for n,v in zip(f,s["coords"]):key(ball,"location",v,n+1)
for action in bpy.data.actions:
  for layer in action.layers:
    for strip in layer.strips:
      for slot in action.slots:
        b=strip.channelbag(slot)
        if b is not None:
          for c in b.fcurves:
            for k in c.keyframe_points:k.interpolation="CONSTANT" if c.data_path.startswith("hide_") else "LINEAR"
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=="VIEW_3D":area.spaces.active.region_3d.view_perspective="CAMERA"
notes=bpy.data.texts.new("证据与方法")
notes.write("粗解后逐项精修。原片分块检测、关节深度与场地投影约束生成13套可编辑骨架代理。看台、人群、篮架、场线都可独立编辑。篮球保留缺测；长遮挡下的人物槽仍可能重关联。参考工程仅用于下一阶段验收。")
scene.frame_set(min(N,126))
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out/"重建.blend"),compress=True)
(w/"blend_check.json").write_text(json.dumps({"cameras":1,"marker_frames":[1],"meshes":sum(o.type=="MESH" for o in scene.objects),"armatures":sum(o.type=="ARMATURE" for o in scene.objects),"trajectories":motion["report"]},ensure_ascii=False,indent=2),encoding="utf-8")
print("CALIBRATED_BASKETBALL_READY",len(scene.objects),motion["report"],flush=True)
bpy.ops.render.render(animation=True)

