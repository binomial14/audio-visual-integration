using System.Collections.Generic;
using System;
using UnityEngine;
using UnityEngine.Rendering;
using Object = UnityEngine.Object;

namespace SyntheticVideo
{
    public static class PilotSceneFactory
    {
        private static readonly Dictionary<string, Material> Materials = new Dictionary<string, Material>();
        private static Mesh ring;
        private static PhysicMaterial contactMaterial;

        public static void PrepareAssets(
            Func<string, Material, Material> storeMaterial = null,
            Func<Mesh, Mesh> storeMesh = null, Func<PhysicMaterial, PhysicMaterial> storePhysics = null)
        {
            Materials.Clear();
            var colors = new Dictionary<string, Color> {
                {"floor", new Color(.63f,.67f,.70f)}, {"wall", new Color(.84f,.86f,.88f)},
                {"shirt", new Color(.07f,.36f,.70f)}, {"pants", new Color(.09f,.14f,.22f)},
                {"skin", new Color(.66f,.39f,.24f)}, {"hair", new Color(.10f,.055f,.035f)},
                {"dark", new Color(.025f,.03f,.04f)}, {"ball", new Color(.94f,.24f,.055f)},
                {"stripe", new Color(.13f,.07f,.035f)}, {"fur", new Color(.63f,.32f,.12f)},
                {"fur_dark", new Color(.25f,.105f,.045f)}, {"cream", new Color(.88f,.73f,.48f)},
                {"tongue", new Color(.75f,.19f,.25f)} };
            Shader shader = Shader.Find("Standard");
            if (shader == null) throw new System.Exception("Built-in Standard shader is unavailable");
            foreach (var pair in colors)
            {
                Material mat = new Material(shader) {name = pair.Key};
                mat.color = pair.Value;
                mat.SetFloat("_Glossiness", .15f);
                Materials.Add(pair.Key, storeMaterial == null ? mat : storeMaterial(pair.Key, mat));
            }
            ring = new Mesh {name = "BallStripe"};
            MakeRing(ring);
            if (storeMesh != null) ring = storeMesh(ring);
            contactMaterial = new PhysicMaterial("Contact");
            contactMaterial.staticFriction = contactMaterial.dynamicFriction = .65f;
            contactMaterial.bounciness = .4f;
            contactMaterial.bounceCombine = PhysicMaterialCombine.Maximum;
            if (storePhysics != null) contactMaterial = storePhysics(contactMaterial);
        }

        private static void MakeRing(Mesh mesh)
        {
            const int major = 40, minor = 8;
            Vector3[] vertices = new Vector3[major * minor];
            Vector3[] normals = new Vector3[vertices.Length];
            int[] triangles = new int[major * minor * 6];
            int k = 0;
            for (int i = 0; i < major; i++)
            for (int j = 0; j < minor; j++)
            {
                float u = 2 * Mathf.PI * i / major, v = 2 * Mathf.PI * j / minor;
                int a = i * minor + j, b = ((i + 1) % major) * minor + j;
                int c = ((i + 1) % major) * minor + (j + 1) % minor, d = i * minor + (j + 1) % minor;
                normals[a] = new Vector3(Mathf.Cos(v) * Mathf.Cos(u), Mathf.Sin(v), Mathf.Cos(v) * Mathf.Sin(u));
                vertices[a] = new Vector3(.49f * Mathf.Cos(u), 0, .49f * Mathf.Sin(u)) + .02f * normals[a];
                triangles[k++] = a; triangles[k++] = d; triangles[k++] = c;
                triangles[k++] = a; triangles[k++] = c; triangles[k++] = b;
            }
            mesh.Clear(); mesh.vertices = vertices; mesh.normals = normals; mesh.triangles = triangles;
            mesh.RecalculateBounds();
        }

        private static void RemoveCollider(GameObject obj)
        {
            Collider collider = obj.GetComponent<Collider>();
            collider.enabled = false;
            if (Application.isPlaying) Object.Destroy(collider);
            else Object.DestroyImmediate(collider);
        }

        private static Transform Joint(string name, Transform parent, Vector3 sourcePosition)
        {
            Transform t = new GameObject(name).transform;
            t.SetParent(parent, false);
            t.localPosition = Coordinates.ToUnity(sourcePosition);
            return t;
        }

        private static Transform Shape(string name, Transform parent, Vector3 sourcePosition,
            Vector3 radii, string color, PrimitiveType kind = PrimitiveType.Sphere, bool collider = false)
        {
            GameObject obj = GameObject.CreatePrimitive(kind);
            obj.name = name;
            obj.transform.SetParent(parent, false);
            obj.transform.localPosition = Coordinates.ToUnity(sourcePosition);
            obj.transform.localScale = 2 * Coordinates.ToUnity(radii);
            obj.GetComponent<Renderer>().sharedMaterial = Materials[color];
            if (!collider) RemoveCollider(obj);
            return obj.transform;
        }

        private static void Bone(string name, Transform parent, Vector3 from, Vector3 to, float radius, string color)
        {
            Vector3 a = Coordinates.ToUnity(from), b = Coordinates.ToUnity(to);
            GameObject obj = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            obj.name = name;
            RemoveCollider(obj);
            obj.transform.SetParent(parent, false);
            obj.transform.localPosition = (a + b) / 2;
            obj.transform.localRotation = Quaternion.FromToRotation(Vector3.up, b - a);
            obj.transform.localScale = new Vector3(2 * radius, (b - a).magnitude / 2, 2 * radius);
            obj.GetComponent<Renderer>().sharedMaterial = Materials[color];
        }

        private static SyntheticActor Person(ObjectSpec spec)
        {
            Transform root = new GameObject(spec.id).transform;
            SyntheticActor a = root.gameObject.AddComponent<SyntheticActor>(); a.specification = spec;
            Shape("shirt", root, new Vector3(0,0,1.28f), new Vector3(.32f,.21f,.43f), "shirt");
            Shape("hips", root, new Vector3(0,0,.88f), new Vector3(.27f,.19f,.16f), "pants");
            Shape("neck", root, new Vector3(0,0,1.70f), new Vector3(.105f,.1f,.16f), "skin");
            a.head = Joint("head_pivot", root, new Vector3(0,0,1.96f));
            Shape("head", a.head, Vector3.zero, new Vector3(.245f,.225f,.29f), "skin");
            Shape("hair", a.head, new Vector3(0,.025f,.18f), new Vector3(.25f,.225f,.145f), "hair");
            foreach (float x in new[] {-.09f,.09f})
            {
                Shape("eye", a.head, new Vector3(x,-.207f,.045f), new Vector3(.025f,.026f,.032f), "dark");
                Shape("ear", a.head, new Vector3(Mathf.Sign(x)*.245f,0,-.01f), new Vector3(.045f,.065f,.085f), "skin");
            }
            Shape("nose", a.head, new Vector3(0,-.234f,-.025f), new Vector3(.04f,.055f,.05f), "skin");
            a.mouth = Shape("mouth", a.head, new Vector3(0,-.215f,-.115f), new Vector3(.08f,.026f,.012f), "dark");
            foreach (bool right in new[] {false,true})
            {
                Transform arm = Joint(right ? "right_arm" : "left_arm", root, new Vector3(right ? .35f : -.35f,0,1.5f));
                Bone("sleeve", arm, Vector3.zero, new Vector3(0,0,-.26f), .105f, "shirt");
                Bone("forearm", arm, new Vector3(0,0,-.25f), new Vector3(0,0,-.49f), .075f, "skin");
                Shape("hand", arm, new Vector3(0,0,-.52f), new Vector3(.085f,.07f,.095f), "skin");
                Transform leg = Joint(right ? "right_leg" : "left_leg", root, new Vector3(right ? .15f : -.15f,0,.88f));
                Bone("trouser", leg, Vector3.zero, new Vector3(0,0,-.74f), .115f, "pants");
                Shape("shoe", leg, new Vector3(0,-.08f,-.78f), new Vector3(.13f,.22f,.10f), "dark");
                if (right) { a.rightArm = arm; a.rightLeg = leg; } else { a.leftArm = arm; a.leftLeg = leg; }
            }
            return a;
        }

        private static SyntheticActor Dog(ObjectSpec spec)
        {
            Transform root = new GameObject(spec.id).transform;
            SyntheticActor a = root.gameObject.AddComponent<SyntheticActor>(); a.specification = spec;
            Shape("body", root, new Vector3(0,.05f,.65f), new Vector3(.29f,.55f,.32f), "fur");
            Shape("chest", root, new Vector3(0,-.3f,.68f), new Vector3(.25f,.22f,.30f), "cream");
            a.head = Joint("head_pivot", root, new Vector3(0,-.46f,.94f));
            Shape("head", a.head, Vector3.zero, new Vector3(.25f,.27f,.25f), "fur");
            Shape("snout", a.head, new Vector3(0,-.25f,-.06f), new Vector3(.17f,.22f,.115f), "cream");
            Shape("nose", a.head, new Vector3(0,-.44f,-.025f), new Vector3(.075f,.06f,.055f), "dark");
            foreach (float x in new[] {-.14f,.14f})
            {
                Shape("eye", a.head, new Vector3(x,-.214f,.09f), new Vector3(.036f,.028f,.04f), "dark");
                Shape("ear", a.head, new Vector3(Mathf.Sign(x)*.245f,.02f,-.02f), new Vector3(.075f,.17f,.22f), "fur_dark");
            }
            a.jaw = Joint("jaw", a.head, new Vector3(0,-.23f,-.14f));
            Shape("mouth_inside", a.jaw, new Vector3(0,-.045f,.01f), new Vector3(.125f,.17f,.028f), "dark");
            Shape("lower_jaw", a.jaw, new Vector3(0,-.045f,-.025f), new Vector3(.14f,.18f,.05f), "cream");
            Shape("tongue", a.jaw, new Vector3(0,-.15f,.035f), new Vector3(.065f,.055f,.012f), "tongue");
            foreach (bool right in new[] {false,true})
            foreach (bool front in new[] {true,false})
            {
                Transform leg = Joint((right ? "right_" : "left_") + (front ? "front_leg" : "back_leg"), root,
                    new Vector3(right ? .2f : -.2f, front ? -.28f : .36f, .57f));
                Bone("leg", leg, Vector3.zero, new Vector3(0,0,-.44f), .073f, "fur");
                Shape("paw", leg, new Vector3(0,-.05f,-.49f), new Vector3(.095f,.14f,.08f), "fur_dark");
                if (right && front) a.rightFrontLeg = leg;
                else if (right) a.rightBackLeg = leg;
                else if (front) a.leftFrontLeg = leg;
                else a.leftBackLeg = leg;
            }
            a.tail = Joint("tail", root, new Vector3(0,.54f,.72f));
            Bone("tail", a.tail, Vector3.zero, new Vector3(0,.32f,.3f), .065f, "fur");
            Shape("tail_tip", a.tail, new Vector3(0,.32f,.3f), new Vector3(.075f,.075f,.075f), "cream");
            return a;
        }

        private static SyntheticActor Ball(ObjectSpec spec, bool drop)
        {
            Transform root = Shape(spec.id, null, Vector3.zero, Vector3.one * SyntheticActor.BallRadius, "ball", collider: drop);
            SyntheticActor a = root.gameObject.AddComponent<SyntheticActor>(); a.specification = spec; a.dropEnabled = drop;
            foreach (Vector3 angles in new[] {Vector3.zero, new Vector3(90,0,0)})
            {
                GameObject stripe = new GameObject("stripe", typeof(MeshFilter), typeof(MeshRenderer));
                stripe.transform.SetParent(root, false);
                stripe.transform.localRotation = Quaternion.Euler(angles);
                stripe.GetComponent<MeshFilter>().sharedMesh = ring;
                stripe.GetComponent<Renderer>().sharedMaterial = Materials["stripe"];
            }
            if (drop)
            {
                a.body = root.gameObject.AddComponent<Rigidbody>();
                a.body.mass = .45f; a.body.drag = .15f; a.body.angularDrag = .2f;
                a.body.isKinematic = true;
                a.body.solverIterations = 20; a.body.solverVelocityIterations = 10;
                a.body.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
                Collider collider = root.GetComponent<Collider>();
                collider.sharedMaterial = contactMaterial; collider.contactOffset = .001f;
            }
            return a;
        }

        public static SyntheticClipPlayer Build(DatasetSpec spec, ClipSpec clip)
        {
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(.55f,.55f,.55f);
            RenderSettings.reflectionIntensity = 0;
            QualitySettings.shadows = ShadowQuality.All;
            QualitySettings.shadowDistance = 35;
            QualitySettings.shadowResolution = ShadowResolution.High;
            Transform floor = Shape("floor", null, new Vector3(0,0,-.1f),
                new Vector3(spec.room.width/2,spec.room.depth/2,.1f), "floor", PrimitiveType.Cube, true);
            floor.GetComponent<Collider>().sharedMaterial = contactMaterial;
            Shape("back_wall", null, new Vector3(0,spec.room.depth/2,spec.room.height/2),
                new Vector3(spec.room.width/2,.08f,spec.room.height/2), "wall", PrimitiveType.Cube);
            foreach (float x in new[] {-spec.room.width/2,spec.room.width/2})
                Shape("side_wall", null, new Vector3(x,0,spec.room.height/2),
                    new Vector3(.08f,spec.room.depth/2,spec.room.height/2), "wall", PrimitiveType.Cube);
            Camera camera = new GameObject("DatasetCamera").AddComponent<Camera>();
            camera.transform.position = Coordinates.ToUnity(spec.camera.position);
            camera.transform.LookAt(Coordinates.ToUnity(spec.camera.look_at), Vector3.up);
            camera.orthographic = true;
            camera.aspect = spec.resolution[0] / (float)spec.resolution[1];
            camera.orthographicSize = spec.camera.orthographic_scale / (2 * camera.aspect);
            camera.nearClipPlane = .1f; camera.farClipPlane = 100;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(.72f,.75f,.78f);
            camera.allowHDR = false; camera.allowMSAA = true;
            foreach (bool key in new[] {true,false})
            {
                Light light = new GameObject(key ? "KeyLight" : "FillLight").AddComponent<Light>();
                light.type = LightType.Directional;
                light.intensity = key ? 1f : .3f;
                light.transform.rotation = Quaternion.Euler(key ? new Vector3(45,-25,0) : new Vector3(35,150,0));
                light.shadows = key ? LightShadows.Soft : LightShadows.None;
                light.shadowBias = .025f;
            }
            var actors = new List<SyntheticActor>();
            foreach (ObjectSpec obj in clip.objects)
            {
                bool drop = System.Array.Exists(clip.actions, action => action.actor == obj.id && action.type == "drop");
                SyntheticActor actor = obj.type == "person" ? Person(obj) : obj.type == "dog" ? Dog(obj) : Ball(obj, drop);
                actors.Add(actor);
            }
            SyntheticClipPlayer player = new GameObject("FiveSecondClip").AddComponent<SyntheticClipPlayer>();
            player.specification = spec; player.clip = clip; player.actors = actors.ToArray(); player.datasetCamera = camera;
            player.ResetSimulation(); player.EvaluateFrame(0);
            return player;
        }
    }
}
