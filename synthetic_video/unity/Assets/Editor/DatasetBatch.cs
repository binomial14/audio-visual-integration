using System;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Debug = UnityEngine.Debug;
using Object = UnityEngine.Object;

namespace SyntheticVideo.Editor
{
    [Serializable] public class SavedSceneCheck
    {
        public string id;
        public int frames;
        public bool passed;
        public float max_position_error_m;
    }
    [Serializable] public class SavedSceneChecks
    { public SavedSceneCheck[] clips; }

    public static class DatasetBatch
    {
        private static string Argument(string name, string fallback)
        {
            string[] args = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(args, name);
            return i >= 0 && i + 1 < args.Length ? args[i + 1] : fallback;
        }

        [MenuItem("Synthetic Video/Export frames and trajectories")]
        public static void Run()
        {
            try
            {
                string configPath = Argument("-syntheticConfig", Path.GetFullPath("Assets/Dataset/scenes.json"));
                string output = Argument("-syntheticOutput", Path.GetFullPath("../output_unity"));
                string only = Argument("-syntheticOnly", "");
                DatasetSpec spec = JsonUtility.FromJson<DatasetSpec>(File.ReadAllText(configPath));
                if (spec == null || spec.schema_version != 1 || spec.duration_s != 5 || spec.fps <= 0)
                    throw new Exception("Expected a valid schema_version 1, five-second dataset specification");
                if (SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Null)
                    throw new Exception("Rendering needs a graphics device; launch without -nographics");
                UnityEngine.Random.InitState(spec.seed);
                PilotSceneBuilder.PrepareAssets();
                foreach (string folder in new[] {"frames", "raw", "trajectories", "thumbnails", "previews"})
                    Directory.CreateDirectory(Path.Combine(output, folder));
                int rendered = 0;
                foreach (ClipSpec clip in spec.clips)
                {
                    if (only.Length > 0 && only != clip.id) continue;
                    Render(spec, clip, output);
                    rendered++;
                }
                if (rendered == 0) throw new Exception("No clips matched the requested id");
                VerifySavedScenes(spec, only, output);
                Debug.Log("SYNTHETIC_UNITY_COMPLETE clips=" + rendered);
                AssetDatabase.SaveAssets();
                if (Application.isBatchMode) EditorApplication.Exit(0);
            }
            catch (Exception exception)
            {
                Debug.LogException(exception);
                if (Application.isBatchMode) EditorApplication.Exit(1);
                else throw;
            }
            finally { EditorUtility.ClearProgressBar(); }
        }

        private static void VerifySavedScenes(DatasetSpec specification, string only, string output)
        {
            var checks = new System.Collections.Generic.List<SavedSceneCheck>();
            foreach (ClipSpec clip in specification.clips)
            {
                if (only.Length > 0 && only != clip.id) continue;
                EditorSceneManager.OpenScene("Assets/GeneratedScenes/" + clip.id + ".unity", OpenSceneMode.Single);
                SyntheticClipPlayer player = Object.FindObjectOfType<SyntheticClipPlayer>();
                if (player == null || player.actors.Length != clip.objects.Length)
                    throw new Exception("Saved scene lost its actor/controller references: " + clip.id);
                foreach (Renderer renderer in Object.FindObjectsOfType<Renderer>())
                {
                    MeshFilter mesh = renderer.GetComponent<MeshFilter>();
                    if (renderer.sharedMaterial == null || mesh == null || mesh.sharedMesh == null)
                        throw new Exception("Saved scene lost a material or mesh: " + clip.id);
                }
                string[] rows = File.ReadAllLines(Path.Combine(output, "trajectories", clip.id + ".jsonl"));
                float maxError = 0;
                bool reportedDifference = false;
                player.ResetSimulation();
                try
                {
                    for (int frame = 0; frame < rows.Length; frame++)
                    {
                        player.EvaluateFrame(frame);
                        FrameSample expected = JsonUtility.FromJson<FrameSample>(rows[frame]);
                        for (int i = 0; i < player.actors.Length; i++)
                        {
                            ObjectSample actual = player.actors[i].Sample(player.datasetCamera,
                                specification.resolution[0], specification.resolution[1]);
                            Vector3 expectedPosition = Coordinates.ToUnity(expected.objects[i].position_m);
                            float error = Vector3.Distance(player.actors[i].transform.position, expectedPosition);
                            maxError = Mathf.Max(maxError, error);
                            if (error > .001f && !reportedDifference)
                            {
                                Debug.Log("SYNTHETIC_RELOAD_DIFFERENCE " + clip.id + " frame=" + frame +
                                    " expected=" + expectedPosition.ToString("F6") + " actual=" + player.actors[i].transform.position.ToString("F6"));
                                reportedDifference = true;
                            }
                            if (Mathf.Abs(actual.mouth_height_m - expected.objects[i].mouth_height_m) > .0001f ||
                                Mathf.Abs(actual.jaw_offset_m - expected.objects[i].jaw_offset_m) > .0001f)
                                throw new Exception("Saved mouth/jaw animation changed: " + clip.id);
                        }
                    }
                    if (maxError > .002f) throw new Exception("Saved scene trajectory changed by " + maxError + " m: " + clip.id);
                    checks.Add(new SavedSceneCheck {id = clip.id, frames = rows.Length, passed = true, max_position_error_m = maxError});
                    Debug.Log("SYNTHETIC_SCENE_RELOAD_OK " + clip.id + " max_position_error_m=" + maxError);
                }
                finally { player.RestorePhysics(); }
            }
            File.WriteAllText(Path.Combine(output, "scene_verification.json"),
                JsonUtility.ToJson(new SavedSceneChecks {clips = checks.ToArray()}, true));
        }

        private static void Render(DatasetSpec spec, ClipSpec clip, string output)
        {
            SyntheticClipPlayer player = PilotSceneBuilder.Build(spec, clip);
            EditorSceneManager.SaveScene(player.gameObject.scene, "Assets/GeneratedScenes/" + clip.id + ".unity");
            DatasetCapture.Render(spec, clip, player, output);
        }
    }
}
