using System;
using UnityEngine;

namespace SyntheticVideo
{
    [Serializable] public class RoomSpec { public float width, depth, height; }
    [Serializable] public class CameraSpec
    { public float[] position, look_at; public float orthographic_scale; }
    [Serializable] public class ObjectSpec
    { public string id, type; public float[] position; }
    [Serializable] public class ActionSpec
    { public string type, actor, source; public float start_s, end_s; public float[] to; }
    [Serializable] public class ClipSpec
    { public string id, description; public ObjectSpec[] objects; public ActionSpec[] actions; }
    [Serializable] public class DatasetSpec
    {
        public int schema_version, seed, fps;
        public float duration_s;
        public int[] resolution;
        public RoomSpec room;
        public CameraSpec camera;
        public ClipSpec[] clips;
    }
    [Serializable] public class ObjectSample
    {
        public string id, type;
        public float[] position_m, unity_position_m, unity_rotation_quaternion_xyzw;
        public float[] projected_bbox_xyxy_px;
        public bool bounds_inside_frame, occlusion_measured;
        public float mouth_height_m, jaw_offset_m;
    }
    [Serializable] public class FrameSample
    { public int frame_index; public double time_s; public ObjectSample[] objects; }
    [Serializable] public class RenderInfo
    {
        public string unity_version, graphics_device, graphics_api, render_pipeline;
        public int frames, fps, physics_substeps_per_frame;
        public float physics_step_s, camera_orthographic_size;
        public double render_seconds;
    }
    public static class Coordinates
    {
        // Public JSON stays [x,y,z], +Z up. Unity uses [x,z,y], +Y up.
        public static Vector3 ToUnity(float[] v) { return new Vector3(v[0], v[2], v[1]); }
        public static Vector3 ToUnity(Vector3 v) { return new Vector3(v.x, v.z, v.y); }
        public static float[] ToSource(Vector3 v) { return new[] {v.x, v.z, v.y}; }
        public static float[] XYZ(Vector3 v) { return new[] {v.x, v.y, v.z}; }
    }
}
