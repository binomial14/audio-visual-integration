using System;
using System.Diagnostics;
using System.IO;
using UnityEngine;
using Debug = UnityEngine.Debug;
using Object = UnityEngine.Object;

namespace SyntheticVideo
{
    public static class DatasetCapture
    {
        public static void Render(DatasetSpec spec, ClipSpec clip, SyntheticClipPlayer player, string output)
        {
            Stopwatch timer = Stopwatch.StartNew();
            int width = spec.resolution[0], height = spec.resolution[1], count = spec.fps * 5;
            string frames = Path.Combine(output, "frames", clip.id);
            Directory.CreateDirectory(frames);
            Camera camera = player.datasetCamera;
            RenderTexture previous = RenderTexture.active;
            RenderTexture target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            target.antiAliasing = 4; target.Create();
            Texture2D image = new Texture2D(width, height, TextureFormat.RGB24, false, false);
            camera.targetTexture = target;
            player.ResetSimulation();
            try
            {
                using (StreamWriter track = new StreamWriter(Path.Combine(output, "trajectories", clip.id + ".jsonl")))
                {
                    for (int frame = 0; frame < count; frame++)
                    {
                        player.EvaluateFrame(frame);
                        var row = new FrameSample {frame_index = frame, time_s = frame / (double)spec.fps,
                            objects = Array.ConvertAll(player.actors, actor => actor.Sample(camera, width, height))};
                        track.WriteLine(JsonUtility.ToJson(row));
                        camera.Render();
                        RenderTexture.active = target;
                        image.ReadPixels(new Rect(0,0,width,height), 0,0, false);
                        image.Apply(false, false);
                        File.WriteAllBytes(Path.Combine(frames, frame.ToString("D4") + ".png"), image.EncodeToPNG());
                        if (frame % spec.fps == 0)
                        {
                            Debug.Log("SYNTHETIC_PROGRESS " + clip.id + " " + frame + "/" + count);
                        }
                    }
                }
                File.Copy(Path.Combine(frames, (count/2).ToString("D4") + ".png"),
                    Path.Combine(output, "thumbnails", clip.id + ".png"), true);
                foreach (int fraction in new[] {15,45,75,105,135})
                {
                    int frame = Math.Min(count - 1, (int)Math.Round(fraction / 150.0 * count));
                    File.Copy(Path.Combine(frames, frame.ToString("D4") + ".png"),
                        Path.Combine(output, "previews", clip.id + "_" + fraction.ToString("D3") + ".png"), true);
                }
                var info = new RenderInfo {unity_version = Application.unityVersion,
                    graphics_device = SystemInfo.graphicsDeviceName, graphics_api = SystemInfo.graphicsDeviceType.ToString(),
                    render_pipeline = "Unity built-in renderer; Standard materials; orthographic camera; 4x MSAA",
                    frames = count, fps = spec.fps, physics_substeps_per_frame = player.substepsPerFrame,
                    physics_step_s = 1f/(spec.fps * player.substepsPerFrame),
                    camera_orthographic_size = camera.orthographicSize, render_seconds = timer.Elapsed.TotalSeconds};
                File.WriteAllText(Path.Combine(output, "raw", clip.id + ".json"), JsonUtility.ToJson(info, true));
                Debug.Log("SYNTHETIC_CLIP_COMPLETE " + clip.id + " frames=" + count + " seconds=" + timer.Elapsed.TotalSeconds);
            }
            finally
            {
                player.RestorePhysics();
                camera.targetTexture = null;
                RenderTexture.active = previous;
                target.Release(); Object.DestroyImmediate(target); Object.DestroyImmediate(image);
            }
        }
    }
}
