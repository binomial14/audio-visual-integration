using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

namespace SyntheticVideo.Editor
{
    // Persist the same assets used by the standalone factory for editable scene replay.
    public static class PilotSceneBuilder
    {
        private static T Store<T>(string path, T source) where T : Object
        {
            T saved = AssetDatabase.LoadAssetAtPath<T>(path);
            if (saved == null) { AssetDatabase.CreateAsset(source, path); return source; }
            EditorUtility.CopySerialized(source, saved);
            Object.DestroyImmediate(source);
            EditorUtility.SetDirty(saved);
            return saved;
        }

        public static void PrepareAssets()
        {
            Directory.CreateDirectory("Assets/GeneratedAssets");
            Directory.CreateDirectory("Assets/GeneratedScenes");
            AssetDatabase.Refresh();
            PilotSceneFactory.PrepareAssets(
                (name, mat) => Store("Assets/GeneratedAssets/" + name + ".mat", mat),
                mesh => Store("Assets/GeneratedAssets/BallStripe.asset", mesh),
                physics => Store("Assets/GeneratedAssets/Contact.physicMaterial", physics));
            AssetDatabase.SaveAssets();
        }

        public static SyntheticClipPlayer Build(DatasetSpec spec, ClipSpec clip)
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            return PilotSceneFactory.Build(spec, clip);
        }
    }
}
