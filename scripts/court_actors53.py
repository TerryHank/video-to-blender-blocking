"""Editable player armatures and procedural spectator stands for court blocking."""
from math import cos,pi,sin
import numpy as np
import bpy
from mathutils import Matrix,Vector
from types import SimpleNamespace

REST={
"pelvis":((0,0,.91),(0,0,1.08),None),
"spine":((0,0,1.02),(0,0,1.52),"pelvis"),
"neck":((0,0,1.52),(0,0,1.67),"spine"),
"head":((0,0,1.67),(0,0,1.91),"neck"),
"upper_arm.L":((-.21,0,1.51),(-.37,0,1.28),"spine"),
"forearm.L":((-.37,0,1.28),(-.48,0,1.06),"upper_arm.L"),
"hand.L":((-.48,0,1.06),(-.53,0,.96),"forearm.L"),
"upper_arm.R":((.21,0,1.51),(.37,0,1.28),"spine"),
"forearm.R":((.37,0,1.28),(.48,0,1.06),"upper_arm.R"),
"hand.R":((.48,0,1.06),(.53,0,.96),"forearm.R"),
"thigh.L":((-.105,0,.96),(-.125,0,.52),"pelvis"),
"shin.L":((-.125,0,.52),(-.134,0,.10),"thigh.L"),
"foot.L":((-.134,0,.10),(-.134,-.17,.057),"shin.L"),
"thigh.R":((.105,0,.96),(.125,0,.52),"pelvis"),
"shin.R":((.125,0,.52),(.134,0,.10),"thigh.R"),
"foot.R":((.134,0,.10),(.134,-.17,.057),"shin.R"),
}

def make_ellipsoid(vertices,polygons,center,radii,segments=10,rings=6,transform=None):
    mark=len(vertices)
    top=Vector((center[0],center[1],center[2]+radii[2]))
    vertices.append(tuple(transform@top if transform is not None else top))
    for j in range(1,rings):
        phi=pi*j/rings
        for i in range(segments):
            a=2*pi*i/segments
            v=Vector((center[0]+radii[0]*sin(phi)*cos(a),
                      center[1]+radii[1]*sin(phi)*sin(a),
                      center[2]+radii[2]*cos(phi)))
            vertices.append(tuple(transform@v if transform is not None else v))
    bottom=len(vertices)
    v=Vector((center[0],center[1],center[2]-radii[2]))
    vertices.append(tuple(transform@v if transform is not None else v))
    for j in range(segments):
        i=(j+1)%segments
        polygons.append((mark,mark+1+j,mark+1+i))
        for row in range(rings-2):
            a=mark+1+row*segments+j;b=mark+1+row*segments+i
            polygons.append((a,a+segments,b+segments,b))
        last=mark+1+(rings-2)*segments
        polygons.append((last+j,bottom,last+i))
    return range(mark,len(vertices))

def sweep(vertices,polygons,matrix,stations,n=12):
    mark=len(vertices)
    for y,rx,rz in stations:
        for j in range(n):
            a=2*pi*j/n
            vertices.append(tuple(matrix@Vector((rx*cos(a),y,rz*sin(a)))))
    for row in range(len(stations)-1):
        for j in range(n):
            i=mark+row*n+j;k=mark+row*n+(j+1)%n
            polygons.append((i,k,k+n,i+n))
    polygons.append(tuple(mark+j for j in range(n-1,-1,-1)))
    end=mark+(len(stations)-1)*n
    polygons.append(tuple(end+j for j in range(n)))
    return range(mark,len(vertices))

def geom_skin(rig,team,collection,mats):
    vertices=[];faces=[];groups={};paint=[]
    for label,pose in rig.pose.bones.items():
        tr=pose.bone.matrix_local
        n=pose.bone.length
        start=len(faces)
        if label=="pelvis":
            groups[label]=sweep(vertices,faces,tr,[(-.07,.13,.11),(0.,.176,.116),(.07,.177,.124),(.19,.155,.110)],14)
            material=0
        elif label=="spine":
            groups[label]=sweep(vertices,faces,tr,[(-.06,.144,.105),(.03,.178,.122),(.18,.157,.113),
                                  (.32,.194,.133),(.45,.216,.126),(.52,.152,.094)],16)
            material=0
        elif label=="head":
            groups[label]=make_ellipsoid(vertices,faces,(0,.108,0),(.096,.099,.134),14,9,tr)
            material=1
        elif label=="neck":
            groups[label]=sweep(vertices,faces,tr,[(-.035,.079,.069),(.075,.069,.061),(.17,.072,.064)],12)
            material=1
        elif label.startswith("foot"):
            groups[label]=make_ellipsoid(vertices,faces,(0,.083,-.01),(.076,.143,.051),12,6,tr)
            material=2
        elif label.startswith("hand"):
            groups[label]=make_ellipsoid(vertices,faces,(0,.055,0),(.051,.078,.044),10,6,tr)
            material=1
        else:
            thick=.077 if label.startswith("thigh") else (.054 if label.startswith("shin") else .056 if label.startswith("upper_arm") else .046)
            groups[label]=sweep(vertices,faces,tr,[(-.028,thick*.63,thick*.68),(.036,thick,thick*.95),
                   (n*.54,thick*.90,thick*.85),(n-.03,thick*.71,thick*.68),(n+.018,thick*.65,thick*.64)],10)
            material=0 if label.startswith(("upper_arm","thigh")) else 1
        paint.extend([material]*(len(faces)-start))
    mesh=bpy.data.meshes.new(rig.name+" · 可编辑蒙皮代理")
    mesh.from_pydata(vertices,[],faces)
    for m in mats:mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index",np.asarray(paint,dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=bool))
    mesh.update()
    skin=bpy.data.objects.new(mesh.name,mesh);collection.objects.link(skin);skin.parent=rig
    for name,data in groups.items():
        vg=skin.vertex_groups.new(name=name);vg.add(list(data),1.,"REPLACE")
    arm=skin.modifiers.new("球员骨架蒙皮","ARMATURE")
    arm.object=rig
    return skin

def key(o,field,value,f):
    setattr(o,field,value)
    o.keyframe_insert(data_path=field,frame=f)

def visible(o,value,f):
    key(o,"hide_render",not value,f);key(o,"hide_viewport",not value,f)

def player(scene,collection,info,materials):
    data=bpy.data.armatures.new(f"篮球分件骨架 {info['id']+1:02d}")
    rig=bpy.data.objects.new(data.name,data)
    collection.objects.link(rig)
    rig.show_in_front=True
    rig["证据等级"]="轨迹对应独立骨架。短遮挡区间按前后姿态接续。"
    rig["队别依据"]=info["team"]
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name,(a,b,parent) in REST.items():
        bone=data.edit_bones.new(name);bone.head=a;bone.tail=b
        if parent:bone.parent=data.edit_bones[parent]
        bone.inherit_scale="NONE"
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    skin=geom_skin(rig,info["team"],collection,materials)
    for bone in rig.pose.bones:bone.rotation_mode="QUATERNION"
    visible(rig,False,0);visible(skin,False,0)
    previous={}
    chain_width={}
    for interval in info["segments"]:
        frames=interval["frames"];positions=interval["joints"]
        visible(rig,True,frames[0]+1);visible(skin,True,frames[0]+1)
        visible(rig,False,frames[-1]+2);visible(skin,False,frames[-1]+2)
        for f,v in zip(frames,positions):
            f+=1
            v=[Vector(x) for x in v]
            origin=(v[15]+v[16])*.5
            origin.z=0.
            v=[x-origin for x in v];key(rig,"location",origin,f)
            pelvis=(v[11]+v[12])*.5
            shoulder=(v[5]+v[6])*.5
            head=(v[0]*2.+v[3]+v[4])*.25+Vector((0,0,.065))
            if head.z<shoulder.z+.19:head=shoulder+Vector((0,0,.23))
            lh,rh=v[9]+(v[9]-v[7])*.37,v[10]+(v[10]-v[8])*.37
            yaw=v[6]-v[5];yaw.z=0.
            forward=Vector((yaw.y,-yaw.x,0))
            if forward.length<.001:forward=Vector((0,-1,0))
            forward.normalize()
            spine_ends={
                "pelvis":(pelvis-Vector((0,0,.12)),pelvis+Vector((0,0,.06))),
                "spine":(pelvis,shoulder),"neck":(shoulder,head-Vector((0,0,.08))),
                "head":(head-Vector((0,0,.086)),head+Vector((0,0,.125))),
                "upper_arm.L":(v[5],v[7]),"forearm.L":(v[7],v[9]),"hand.L":(v[9],lh),
                "upper_arm.R":(v[6],v[8]),"forearm.R":(v[8],v[10]),"hand.R":(v[10],rh),
                "thigh.L":(v[11],v[13]),"shin.L":(v[13],v[15]),
                "foot.L":(v[15],v[15]+forward*.16-Vector((0,0,.044))),
                "thigh.R":(v[12],v[14]),"shin.R":(v[14],v[16]),
                "foot.R":(v[16],v[16]+forward*.16-Vector((0,0,.044))),
            }
            world={}
            for name,(p1,p2) in spine_ends.items():
                b=rig.pose.bones[name]
                d=p2-p1
                # A stable body axis resolves axial rotation at nearly vertical bones.
                if d.length>.008:
                    axis=d.normalized()
                    lateral=forward.cross(axis)
                    prior_lateral=chain_width.get(name)
                    if lateral.length<.18 and prior_lateral is not None:
                        lateral=prior_lateral-prior_lateral.dot(axis)*axis
                    if lateral.length<.04:
                        lateral=Vector((0,0,1)).cross(axis)
                    if lateral.length<.04:
                        lateral=Vector((1,0,0)).cross(axis)
                    lateral.normalize()
                    if prior_lateral is not None and lateral.dot(prior_lateral)<0:lateral.negate()
                    chain_width[name]=lateral.copy()
                    q=Matrix((lateral,axis,lateral.cross(axis))).transposed().to_quaternion()
                else:q=None
                if q is None:q=Vector((0,0,1)).to_track_quat("Y","Z")
                scaling=(1.,max(.22,min(2.1,d.length/b.bone.length)),1.)
                m=Matrix.LocRotScale(p1,q,scaling)
                parent=b.parent
                if parent:
                    basis=b.bone.convert_local_to_pose(m,b.bone.matrix_local,
                           parent_matrix=world[parent.name],parent_matrix_local=parent.bone.matrix_local,invert=True)
                else:basis=b.bone.convert_local_to_pose(m,b.bone.matrix_local,invert=True)
                loc,rot,scale=basis.decompose()
                if name in previous:rot.make_compatible(previous[name])
                previous[name]=rot.copy();world[name]=m
                key(b,"location",loc,f);key(b,"rotation_quaternion",rot,f);key(b,"scale",scale,f)
    return rig

def crowd_mesh(name,seats,collection,mats):
    vertices=[];faces=[];colors=[]
    rng=np.random.default_rng(42)
    for x,y,z,facing in seats:
        h=float(rng.uniform(.85,1.11))
        width=float(rng.uniform(.82,1.10))
        theta=pi*facing/2
        rotation=Matrix.Rotation(theta,4,"Z")
        tr=Matrix.Translation((x,y,z))@rotation
        before=len(faces)
        make_ellipsoid(vertices,faces,(0,0,.40*h),(.195*width,.102,.218*h),6,4,tr)
        make_ellipsoid(vertices,faces,(0,-.012,.669*h),(.087,.081,.103),7,5,tr)
        make_ellipsoid(vertices,faces,(-.148,-.112,.186*h),(.066,.158,.074),5,3,tr)
        make_ellipsoid(vertices,faces,(.137,-.112,.186*h),(.064,.158,.072),5,3,tr)
        colors.extend([int(rng.integers(len(mats)))]*(len(faces)-before))
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(vertices,[],faces);mesh.update()
    for m in mats:mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index",np.asarray(colors,dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=np.bool_))
    ob=bpy.data.objects.new(name,mesh);collection.objects.link(ob)
    ob["建模来源"]="根据原片可见的看台坡度与排布粗建，座位与人形为布局代理。"
    return ob

