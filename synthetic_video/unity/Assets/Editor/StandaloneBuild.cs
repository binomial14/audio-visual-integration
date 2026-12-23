using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace SyntheticVideo.Editor
{
    public static class StandaloneBuild
    {
        public static void Run()
        {
            try
            {
                string platform = StandaloneDatasetRunner.Argument("-syntheticTarget", "linux");
                BuildTarget target = platform == "linux" ? BuildTarget.StandaloneLinux64 : BuildTarget.StandaloneOSX;
                if (platform != "linux" && platform != "mac") throw new Exception("Target must be linux or mac");
                if (!BuildPipeline.IsBuildTargetSupported(BuildTargetGroup.Standalone, target))
                    throw new Exception("Install Linux Build Support (Mono) for Unity " + Application.unityVersion +
                        " in Unity Hub > Installs > Add modules; a Dedicated Server module cannot render video.");
                string output = StandaloneDatasetRunner.Argument("-syntheticBuildOutput");
                if (string.IsNullOrEmpty(output)) throw new Exception("Missing build output path");
                Directory.CreateDirectory("Assets/Worker");
                var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
                // Reference Standard explicitly so shader stripping retains the runtime factory's shader.
                var reference = GameObject.CreatePrimitive(PrimitiveType.Cube);
                reference.name = "StandardShaderBuildReference";
                reference.GetComponent<Renderer>().sharedMaterial = new Material(Shader.Find("Standard"));
                const string materialPath = "Assets/Worker/Standard.mat";
                if (AssetDatabase.LoadAssetAtPath<Material>(materialPath) == null)
                    AssetDatabase.CreateAsset(reference.GetComponent<Renderer>().sharedMaterial, materialPath);
                reference.GetComponent<Renderer>().sharedMaterial = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
                reference.SetActive(false);
                const string scenePath = "Assets/Worker/Bootstrap.unity";
                EditorSceneManager.SaveScene(scene, scenePath);
                PlayerSettings.SetScriptingBackend(BuildTargetGroup.Standalone, ScriptingImplementation.Mono2x);
                PlayerSettings.productName = "SyntheticVideo";
                PlayerSettings.companyName = "SyntheticVideoPilot";
                PlayerSettings.runInBackground = true;
                PlayerSettings.resizableWindow = false;
                PlayerSettings.defaultScreenWidth = 640;
                PlayerSettings.defaultScreenHeight = 360;
                PlayerSettings.SetUseDefaultGraphicsAPIs(target, false);
                PlayerSettings.SetGraphicsAPIs(target, target == BuildTarget.StandaloneLinux64 ?
                    new[] {GraphicsDeviceType.Vulkan} : new[] {GraphicsDeviceType.Metal});
                BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
                    scenes = new[] {scenePath}, locationPathName = output,
                    target = target, subtarget = (int)StandaloneBuildSubtarget.Player, options = BuildOptions.None});
                if (report.summary.result != BuildResult.Succeeded)
                    throw new Exception("Standalone build failed: " + report.summary.result);
                Debug.Log("SYNTHETIC_BUILD_COMPLETE " + output);
                EditorApplication.Exit(0);
            }
            catch (Exception error) { Debug.LogException(error); EditorApplication.Exit(1); }
        }
    }
}
