"""Write and verify an editable Omniverse basketball stage in headless Kit."""

import json
import math
import os
from pathlib import Path
import statistics
import traceback


# Joint bone targets correspond to the calibrated COCO world measurements.
DIRECTIONS = {
    'L_Upperarm': (5,7,'L_Forearm'), 'R_Upperarm': (6,8,'R_Forearm'),
    'L_Forearm': (7,9,'L_Hand'), 'R_Forearm': (8,10,'R_Hand'),
    'L_Thigh': (11,13,'L_Calf'), 'R_Thigh': (12,14,'R_Calf'),
    'L_Calf': (13,15,'L_Foot'), 'R_Calf': (14,16,'R_Foot'),
}


def main():
    import omni.usd
    import omni.client as client
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdSkel,Vt

    def read(path):
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))

    request = read(os.environ['OMNIVERSE_V6_REQUEST'])
    selection = read(request['asset_selection'])
    delivery = Path(request['run_dir'])
    source = read(delivery/'motion-v6.json')
    camera = read(delivery/'camera.json')
    perception = read(delivery/'perception-receipt.json')
    source_count = int(source['report']['source_frames'])
    assert source_count == perception['frames'] == len(camera['params'])
    assert source['figures'], 'No supported people in the solved motion'
    selected = {role: selection[role]['selected']['url'] for role in ('light', 'dark', 'ball')}
    assets_uri = request['placement_stage']
    assert all(uri.startswith('omniverse://') for uri in [assets_uri, *selected.values()])
    print('Nucleus references', selected, flush=True)
    scratch = Path(request['output'])
    assert not scratch.exists(), f'Choose a fresh output path: {scratch}'
    layer = Sdf.Layer.CreateNew(scratch.as_posix())
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Scene').GetPrim())
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(source_count)
    stage.SetFramesPerSecond(camera['fps'])
    stage.SetTimeCodesPerSecond(camera['fps'])
    layer.customLayerData = {
        'v6SourceSHA256': perception['source_sha256'],
        'v6Segmentation': perception['segmentation']['version'],
        'v6SegmentationModelSHA256': perception['segmentation']['model_sha256'],
    }
    UsdGeom.SetStageMetersPerUnit(stage,1)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    assets = UsdGeom.Scope.Define(stage, '/Scene/Assets').GetPrim()
    assets.GetReferences().AddReference(assets_uri, Sdf.Path('/Scene/Assets'))
    assert len(assets.GetChildren()) >= 3, 'The registered static court layer must resolve'
    UsdGeom.Scope.Define(stage, '/Scene/Cameras')
    flip_cv = Gf.Matrix3d(1,0,0, 0,-1,0, 0,0,-1)
    width, height = camera['size']
    center = Gf.Vec3d(*camera['center'])
    for name, offset in (('Original_Recovered', 0.), ('Right_0_9m', .9)):
        lens = UsdGeom.Camera.Define(stage, '/Scene/Cameras/' + name)
        lens.GetHorizontalApertureAttr().Set(36.)
        lens.GetVerticalApertureAttr().Set(36. * height / width)
        lens.GetClippingRangeAttr().Set(Gf.Vec2f(.03, 320.))
        op = UsdGeom.Xformable(lens).AddTransformOp()
        for frame, values in enumerate(camera['params'], 1):
            direction = Gf.Vec3d(*values[:3])
            magnitude = direction.GetLength()
            world_to_cv = Gf.Matrix3d(1)
            if magnitude > 1e-12:
                world_to_cv.SetRotate(Gf.Rotation(direction / magnitude, math.degrees(magnitude)))
            camera_to_world = flip_cv * world_to_cv.GetTranspose()
            position = center + offset * camera_to_world.GetRow(0)
            op.Set(Gf.Matrix4d(camera_to_world, position), frame)
            lens.GetFocalLengthAttr().Set(36. * math.exp(values[3]) / width, frame)

    up = Gf.Vec3d(0,0,1)
    UsdGeom.Xform.Define(stage,'/Scene/Players')

    def pose_visibility(prim, frames):
        attr=UsdGeom.Imageable(prim).CreateVisibilityAttr()
        attr.Set(UsdGeom.Tokens.invisible)
        numbers=sorted(set(frames))
        if numbers and numbers[0] > stage.GetStartTimeCode():
            attr.Set(UsdGeom.Tokens.invisible, stage.GetStartTimeCode())
        for i,frame in enumerate(numbers):
            if i==0 or frame>numbers[i-1]+1:
                attr.Set(UsdGeom.Tokens.inherited,frame)
            if i+1==len(numbers) or numbers[i+1]>frame+1:
                attr.Set(UsdGeom.Tokens.invisible,frame+1)

    def rotation(matrix):
        return Gf.Matrix3d(1).SetRotate(matrix.ExtractRotation())

    def quat(matrix):
        value=Gf.Matrix4d(matrix,Gf.Vec3d(0.)).ExtractRotationQuat()
        return Gf.Quatf(value.GetReal(),Gf.Vec3f(value.GetImaginary()))

    class Rig:
        def __init__(self,url):
            template=Usd.Stage.Open(url)
            assert template
            skeleton=next(UsdSkel.Skeleton(p) for p in template.Traverse() if p.IsA(UsdSkel.Skeleton))
            self.joints=skeleton.GetJointsAttr().Get()
            self.parents=UsdSkel.Topology(self.joints).GetParentIndices()
            self.rest=skeleton.GetRestTransformsAttr().Get()
            self.global_rest=[]
            self.names={str(joint).rsplit('/',1)[-1]:i for i,joint in enumerate(self.joints)}
            self.to_asset=UsdGeom.XformCache().GetLocalToWorldTransform(skeleton.GetPrim())
            self.to_skeleton=self.to_asset.GetInverse()
            for rest,p in zip(self.rest,self.parents):
                self.global_rest.append(rest if p<0 else rest*self.global_rest[p])
            self.local_rotations=[rotation(value) for value in self.rest]
            self.global_rotations=[rotation(value) for value in self.global_rest]
            self.locations=[value.ExtractTranslation() for value in self.global_rest]
            self.hip=self.to_asset.Transform(self.locations[self.names['Hip']])
            armline=self.to_asset.TransformDir(self.locations[self.names['L_Upperarm']]-
                                                self.locations[self.names['R_Upperarm']])
            self.model_yaw=math.atan2(armline[1],armline[0])
            self.dirs={}
            for joint,(a,b,child) in DIRECTIONS.items():
                i,t=self.names[joint],self.names[child]
                self.dirs[i]=(a,b,(self.locations[t]-self.locations[i]).GetNormalized())
            leg_names=('L_Thigh','L_Calf','L_Foot')
            p=[self.to_asset.Transform(self.locations[self.names[name]]) for name in leg_names]
            self.leg=(p[1]-p[0]).GetLength()+(p[2]-p[1]).GetLength()
            self.spine=self.names['Spine01']
            self.spine_dir=(self.locations[self.names['Spine02']]-self.locations[self.spine]).GetNormalized()
            self.head=self.names['Head']
            self.head_dir=(self.locations[self.head]-self.locations[self.names['Spine02']]).GetNormalized()
            self.local_t=Vt.Vec3fArray([Gf.Vec3f(x.ExtractTranslation()) for x in self.rest])
            self.local_s=Vt.Vec3hArray([Gf.Vec3h(1.,1.,1.)]*len(self.joints))
            # Keep the downloaded skeleton's full local rest pose on unmapped joints.
            self.rest_q=[quat(m) for m in self.local_rotations]

        def evaluate(self,joint_points,previous_yaw,scale):
            p=[Gf.Vec3d(*j) for j in joint_points]
            hip=(p[11]+p[12])*.5
            shoulder=(p[5]+p[6])*.5
            across=(p[5]-p[6])+(p[11]-p[12])*.4
            yaw=math.atan2(across[1],across[0])-self.model_yaw if math.hypot(across[0],across[1])>.03 else previous_yaw
            root_rotation=Gf.Matrix3d(1).SetRotate(Gf.Rotation(up,math.degrees(yaw)))
            transform=Gf.Matrix4d(root_rotation*scale,hip-(self.hip*root_rotation)*scale)
            invroot=root_rotation.GetInverse()
            targets={i:((p[b]-p[a]),direction) for i,(a,b,direction) in self.dirs.items()}
            targets[self.spine]=(shoulder-hip,self.spine_dir)
            targets[self.head]=((sum(p[:5],Gf.Vec3d(0.))*.2)-shoulder,self.head_dir)
            world=[]
            keys=[]
            for i,parent in enumerate(self.parents):
                parent_r=world[parent] if parent>=0 else Gf.Matrix3d(1)
                if i in targets and targets[i][0].GetLength()>.018:
                    vector,ref=targets[i]
                    aiming=self.to_skeleton.TransformDir(vector*invroot).GetNormalized()
                    delta=Gf.Matrix3d(1).SetRotate(Gf.Rotation(ref,aiming))
                    aim=self.global_rotations[i]*delta
                    local=aim*parent_r.GetInverse()
                    keys.append(quat(local))
                    world.append(aim)
                else:
                    keys.append(self.rest_q[i])
                    world.append(self.local_rotations[i]*parent_r)
            return transform,Vt.QuatfArray(keys),yaw

    rigs={}
    applied=[]
    for actor in source['figures']:
        role='light' if actor['jersey']>=120. else 'dark'
        uri=selected[role]
        if uri not in rigs:
            rigs[uri]=Rig(uri)
        rig=rigs[uri]
        key='/Scene/Players/Track_%02d'%actor['id']
        obj=UsdGeom.Xform.Define(stage,key)
        asset=UsdGeom.Xform.Define(stage,key+'/Asset')
        asset.GetPrim().GetReferences().AddReference(uri)
        skeleton=next(UsdSkel.Skeleton(p) for p in Usd.PrimRange(asset.GetPrim()) if p.IsA(UsdSkel.Skeleton))
        drive=UsdSkel.Animation.Define(stage,key+'/DetectedPose')
        drive.CreateJointsAttr().Set(rig.joints)
        drive.CreateTranslationsAttr().Set(rig.local_t)
        drive.CreateScalesAttr().Set(rig.local_s)
        rotations=drive.CreateRotationsAttr()
        bind=UsdSkel.BindingAPI.Apply(skeleton.GetPrim())
        bind.CreateAnimationSourceRel().SetTargets([drive.GetPath()])
        legs=[]
        for row in actor['joints']:
            p=[Gf.Vec3d(*j) for j in row]
            legs.append(sum((p[a]-p[b]).GetLength()+(p[b]-p[c]).GetLength() for a,b,c in ((11,13,15),(12,14,16)))/2.)
        scale=max(.006,min(.013,statistics.median(legs)/rig.leg))
        frame_numbers=[i+1 for i in actor['frames']]
        yaw=0.
        motion=obj.AddTransformOp()
        for frame,row in zip(frame_numbers,actor['joints']):
            matrix,orientation,yaw=rig.evaluate(row,yaw,scale)
            motion.Set(matrix,frame)
            rotations.Set(orientation,frame)
        pose_visibility(obj.GetPrim(),frame_numbers)
        obj.GetPrim().SetCustomDataByKey('nucleus_asset',uri)
        obj.GetPrim().SetCustomDataByKey('source_track',actor['id'])
        applied.append({'track':actor['id'],'prim':key,'asset':uri,'pose_samples':len(frame_numbers),
                        'scale_to_m':scale,'skeleton':str(skeleton.GetPath())})
        if len(applied)%12==0:
            print('Kit authored skinned track',len(applied),'/',len(source['figures']),flush=True)

    ball_uri=selected['ball']
    ball=UsdGeom.Xform.Define(stage,'/Scene/Basketball')
    ball_mesh=UsdGeom.Xform.Define(stage,'/Scene/Basketball/Asset')
    ball_mesh.GetPrim().GetReferences().AddReference(ball_uri)
    bound=UsdGeom.BBoxCache(1,[UsdGeom.Tokens.default_]).ComputeLocalBound(ball_mesh.GetPrim()).ComputeAlignedRange()
    center=(bound.GetMin()+bound.GetMax())*.5
    dia=max(bound.GetSize())
    assert .15<dia<.4,dia
    scale=.242/dia
    ball_mesh.AddTransformOp().Set(Gf.Matrix4d(Gf.Matrix3d(1.)*scale,-center*scale))
    path=ball.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    ball_frames=[]
    for f,x,y,z,_ in source['ball']:
        frame=int(f)+1
        path.Set(Gf.Vec3d(x,y,z),frame)
        ball_frames.append(frame)
    pose_visibility(ball.GetPrim(),ball_frames)
    ball.GetPrim().SetCustomDataByKey('nucleus_asset',ball_uri)
    layer.Save()

    context = omni.usd.get_context()
    assert context.open_stage(scratch.as_posix())
    final=context.get_stage()
    assert final.GetEndTimeCode()==source_count
    assert len(final.GetPrimAtPath('/Scene/Players').GetChildren())==len(applied)
    for item in (applied[0],applied[len(applied)//2],applied[-1]):
        p=final.GetPrimAtPath(item['prim'])
        an=UsdSkel.Animation.Get(final,item['prim']+'/DetectedPose')
        assert len(an.GetRotationsAttr().GetTimeSamples())==item['pose_samples']
        sk=UsdSkel.Skeleton.Get(final,item['skeleton'])
        assert UsdSkel.BindingAPI(sk.GetPrim()).GetAnimationSourceRel().GetTargets()==[an.GetPath()]
        skelroot=sk.GetPrim().GetParent()
        while skelroot and not skelroot.IsA(UsdSkel.Root):
            skelroot=skelroot.GetParent()
        assert skelroot,sk.GetPath()
        cache=UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(skelroot),Usd.PrimDefaultPredicate)
        query=cache.GetSkelQuery(sk)
        assert query and query.GetAnimQuery()
        sample=an.GetRotationsAttr().GetTimeSamples()[0]
        rigged=query.ComputeJointSkelTransforms(sample)
        at_rest=query.ComputeJointSkelTransforms(sample,atRest=True)
        assert any(r!=r0 for r,r0 in zip(rigged,at_rest)),item['track']
    active_ball=final.GetPrimAtPath('/Scene/Basketball')
    assert len(UsdGeom.Xformable(active_ball).GetTimeSamples())==len(ball_frames)
    expected = {row['prim']: {f+1 for f in actor['frames']} for row,actor in zip(applied,source['figures'])}
    expected['/Scene/Basketball'] = set(ball_frames)
    count = [0] * source_count
    for path, visible in expected.items():
        imageable = UsdGeom.Imageable(final.GetPrimAtPath(path))
        for frame in range(1, source_count+1):
            rendered = imageable.ComputeVisibility(frame) != UsdGeom.Tokens.invisible
            assert rendered == (frame in visible), (path, frame, rendered)
            if rendered and path != '/Scene/Basketball':
                count[frame-1] += 1
    cameras = [p for p in final.Traverse() if p.IsA(UsdGeom.Camera)]
    assert len(cameras) == 2
    for prim in cameras:
        assert len(UsdGeom.Xformable(prim).GetTimeSamples()) == source_count
        assert len(UsdGeom.Camera(prim).GetFocalLengthAttr().GetTimeSamples()) == source_count
    original_camera = UsdGeom.Camera.Get(final, '/Scene/Cameras/Original_Recovered')
    observations = read(delivery/'court_observations.json')
    errors = []
    for row in observations:
        frame = row['frame'] + 1
        to_camera = UsdGeom.XformCache(frame).GetLocalToWorldTransform(original_camera.GetPrim()).GetInverse()
        focal = original_camera.GetFocalLengthAttr().Get(frame) * 640 / 36
        for xyz, uv in zip(row['xyz'], row['uv']):
            x, y, z = to_camera.Transform(Gf.Vec3d(*xyz))
            if z < 0:
                errors.append(math.hypot(320 - focal*x/z - uv[0], 180 + focal*y/z - uv[1]))
    assert errors, 'Court landmarks must project in front of the authored camera'
    errors.sort()
    fit = {'samples': len(errors), 'p50_px_at_640': statistics.median(errors),
           'p90_px_at_640': errors[round(.9*(len(errors)-1))]}
    result={'workflow':'V5.6 observation and camera → Omniverse Kit / UsdSkel → Nucleus',
            'stage':scratch.as_posix(),'static_placement':assets_uri,
            'source_sha256':perception['source_sha256'], 'segmentation':perception['segmentation']['version'],
            'frames':source_count,'fps':camera['fps'],'cameras':2,
            'animated_tracks':len(applied),'pose_samples':sum(row['pose_samples'] for row in applied),
            'visible_people_per_frame':count,'frame_visibility_verified':True,'court_fit':fit,
            'ball_samples':len(ball_frames),'ball_asset':ball_uri,'reopened_in_kit':True,
            'published':False,'tracks':applied}
    receipt = delivery/'kit-v6-receipt.json'
    receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    output = request.get('publish_url')
    if output:
        assert output.startswith('omniverse://') and output.endswith('.usd')
        destination = output.rsplit('/', 1)[0]
        status=client.create_folder(destination)
        assert status.name in ('OK','ERROR_ALREADY_EXISTS'),status
        status=client.copy(scratch.as_posix(),output,client.CopyBehavior.ERROR_IF_EXISTS)
        assert status==client.Result.OK,status
        assert context.open_stage(output)
        assert context.get_stage().GetRootLayer().identifier == output
        result.update(stage=output,published=True)
        receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('KIT_NUCLEUS_OK',json.dumps({k:v for k,v in result.items()
                                      if k not in ('tracks','visible_people_per_frame')}),flush=True)


if __name__=='__main__':
    import omni.kit.app

    try:
        main()
        code=0
    except Exception:
        traceback.print_exc()
        code=3
    omni.kit.app.get_app().post_quit(code)
