using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace SyntheticVideo
{
    [Serializable] public class ReplayCheck
    { public string id; public int frames; public bool passed; public float max_position_error_m; }
    [Serializable] public class ReplayChecks
    { public string mode = "runtime_reset_replay"; public ReplayCheck[] clips; }

    // Created only in a compiled player explicitly launched as a dataset worker.
    public class StandaloneDatasetRunner : MonoBehaviour
    {
        public static string Argument(string name, string fallback = "")
        {
            string[] args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, name);
            return index >= 0 && index + 1 < args.Length ? args[index + 1] : fallback;
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Bootstrap()
        {
            if (Application.isEditor || Array.IndexOf(Environment.GetCommandLineArgs(), "-syntheticWorker") < 0) return;
            var runner = new GameObject("DatasetWorker");
            DontDestroyOnLoad(runner);
            runner.AddComponent<StandaloneDatasetRunner>();
        }

        private IEnumerator Start()
        {
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            yield return null;
            DatasetSpec spec = null;
            string output = Argument("-syntheticOutput");
            string only = Argument("-syntheticOnly");
            try
            {
                if (string.IsNullOrEmpty(output)) throw new Exception("Missing -syntheticOutput");
                if (SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Null)
                    throw new Exception("Rendering requires graphics; do not use -nographics or Dedicated Server builds");
                spec = JsonUtility.FromJson<DatasetSpec>(File.ReadAllText(Argument("-syntheticConfig")));
                if (spec == null || spec.schema_version != 1 || spec.duration_s != 5 || spec.fps <= 0)
                    throw new Exception("Expected the validated five-second pilot specification");
                UnityEngine.Random.InitState(spec.seed);
                PilotSceneFactory.PrepareAssets();
                foreach (string folder in new[] {"frames", "raw", "trajectories", "thumbnails", "previews"})
                    Directory.CreateDirectory(Path.Combine(output, folder));
            }
            catch (Exception error) { Fail(error); yield break; }

            var checks = new List<ReplayCheck>();
            foreach (ClipSpec clip in spec.clips)
            {
                if (only.Length > 0 && only != clip.id) continue;
                Scene scene = SceneManager.CreateScene("Dataset_" + clip.id);
                SceneManager.SetActiveScene(scene);
                SyntheticClipPlayer player = null;
                try
                {
                    player = PilotSceneFactory.Build(spec, clip);
                    player.enabled = false; // Only explicit frame stepping drives this worker.
                }
                catch (Exception error) { Fail(error); yield break; }
                yield return null; // Complete deferred collider destruction before simulation.
                try
                {
                    DatasetCapture.Render(spec, clip, player, output);
                    checks.Add(VerifyReplay(spec, clip, player, output));
                }
                catch (Exception error) { Fail(error); yield break; }
                yield return SceneManager.UnloadSceneAsync(scene);
            }
            if (checks.Count == 0) { Fail(new Exception("No clips matched")); yield break; }
            File.WriteAllText(Path.Combine(output, "replay_verification.json"),
                JsonUtility.ToJson(new ReplayChecks {clips = checks.ToArray()}, true));
            Debug.Log("SYNTHETIC_UNITY_COMPLETE clips=" + checks.Count);
            Application.Quit(0);
        }

        private static ReplayCheck VerifyReplay(DatasetSpec spec, ClipSpec clip, SyntheticClipPlayer player, string output)
        {
            string[] rows = File.ReadAllLines(Path.Combine(output, "trajectories", clip.id + ".jsonl"));
            if (rows.Length != spec.fps * 5) throw new Exception("Incomplete trajectory: " + clip.id);
            player.ResetSimulation();
            float maxError = 0;
            try
            {
                for (int frame = 0; frame < rows.Length; frame++)
                {
                    player.EvaluateFrame(frame);
                    FrameSample expected = JsonUtility.FromJson<FrameSample>(rows[frame]);
                    for (int i = 0; i < player.actors.Length; i++)
                    {
                        ObjectSample actual = player.actors[i].Sample(player.datasetCamera, spec.resolution[0], spec.resolution[1]);
                        maxError = Mathf.Max(maxError, Vector3.Distance(player.actors[i].transform.position,
                            Coordinates.ToUnity(expected.objects[i].position_m)));
                        if (Mathf.Abs(actual.mouth_height_m - expected.objects[i].mouth_height_m) > .0001f ||
                            Mathf.Abs(actual.jaw_offset_m - expected.objects[i].jaw_offset_m) > .0001f)
                            throw new Exception("Mouth/jaw replay mismatch: " + clip.id);
                    }
                }
                if (maxError > .002f) throw new Exception("Runtime replay mismatch: " + clip.id + " error=" + maxError);
                return new ReplayCheck {id = clip.id, frames = rows.Length, passed = true, max_position_error_m = maxError};
            }
            finally { player.RestorePhysics(); }
        }

        private static void Fail(Exception error)
        {
            Debug.LogException(error);
            Application.Quit(1);
        }
    }
}
