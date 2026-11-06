using UnityEngine;

namespace SyntheticVideo
{
    public class SyntheticActor : MonoBehaviour
    {
        public const float BallRadius = .28f;
        public ObjectSpec specification;
        public Transform head, mouth, jaw, leftArm, rightArm, leftLeg, rightLeg;
        public Transform leftFrontLeg, rightFrontLeg, leftBackLeg, rightBackLeg, tail;
        public Rigidbody body;
        public bool dropEnabled;
        [System.NonSerialized] public bool released;

        public void ResetActor()
        {
            released = false;
            transform.position = Coordinates.ToUnity(specification.position);
            transform.rotation = Quaternion.identity;
            if (body != null)
            {
                // These native overrides are not retained in the saved scene's
                // Rigidbody/Collider YAML. Reapply them for export and Play mode.
                body.solverIterations = 20;
                body.solverVelocityIterations = 10;
                body.GetComponent<Collider>().contactOffset = .001f;
                if (!body.isKinematic) { body.velocity = Vector3.zero; body.angularVelocity = Vector3.zero; }
                body.isKinematic = true;
                body.position = transform.position;
                body.rotation = transform.rotation;
            }
        }

        public void ApplyPose(float time, ActionSpec[] actions)
        {
            if (dropEnabled)
            {
                if (!released) transform.position = Coordinates.ToUnity(specification.position);
                return;
            }
            Vector3 sourcePosition = new Vector3(specification.position[0], specification.position[1], specification.position[2]);
            transform.position = Coordinates.ToUnity(sourcePosition);
            transform.rotation = Quaternion.identity;
            foreach (Transform part in new[] {head, leftArm, rightArm, leftLeg, rightLeg,
                     leftFrontLeg, rightFrontLeg, leftBackLeg, rightBackLeg, tail})
                if (part != null) part.localRotation = Quaternion.identity;
            if (mouth != null) mouth.localScale = new Vector3(.16f, .024f, .052f);
            if (jaw != null) jaw.localPosition = new Vector3(0, -.14f, -.23f);

            foreach (ActionSpec action in actions)
            {
                if (action.actor != specification.id || (action.type != "move" && action.type != "run")) continue;
                Vector3 end = new Vector3(action.to[0], action.to[1], action.to[2]);
                Vector3 direction = end - sourcePosition;
                float heading = Mathf.Atan2(direction.x, -direction.y);
                float u = Mathf.Clamp01((time - action.start_s) / (action.end_s - action.start_s));
                sourcePosition = Vector3.Lerp(sourcePosition, end, u);
                transform.position = Coordinates.ToUnity(sourcePosition);
                transform.rotation = Quaternion.Euler(0, -heading * Mathf.Rad2Deg, 0);
                if (specification.type == "ball")
                {
                    float distance = (new Vector2(sourcePosition.x - specification.position[0],
                                                   sourcePosition.y - specification.position[1])).magnitude;
                    // Roll in the current travel direction, including after coming to rest.
                    transform.rotation = Quaternion.AngleAxis(distance / BallRadius * Mathf.Rad2Deg,
                        Vector3.Cross(Vector3.up, Coordinates.ToUnity(direction).normalized));
                }
                if (time < action.start_s || time >= action.end_s) continue;
                bool running = action.type == "run";
                float phase = 2 * Mathf.PI * (running ? 3.2f : 1.6f) * (time - action.start_s);
                float swing = Mathf.Sin(phase) * (running ? .72f : .35f) * Mathf.Rad2Deg;
                if (specification.type == "person")
                {
                    leftLeg.localRotation = Quaternion.Euler(-swing, 0, 0);
                    rightLeg.localRotation = Quaternion.Euler(swing, 0, 0);
                    leftArm.localRotation = Quaternion.Euler(swing * .8f, 0, 0);
                    rightArm.localRotation = Quaternion.Euler(-swing * .8f, 0, 0);
                    transform.position += Vector3.up * Mathf.Abs(Mathf.Sin(phase)) * (running ? .08f : .025f);
                }
                if (specification.type == "dog")
                {
                    leftFrontLeg.localRotation = rightBackLeg.localRotation = Quaternion.Euler(-swing, 0, 0);
                    rightFrontLeg.localRotation = leftBackLeg.localRotation = Quaternion.Euler(swing, 0, 0);
                    tail.localRotation = Quaternion.Euler(0, 0, -.22f * Mathf.Sin(phase) * Mathf.Rad2Deg);
                    transform.position += Vector3.up * Mathf.Abs(Mathf.Sin(phase)) * (running ? .07f : .015f);
                }
            }
            foreach (ActionSpec action in actions)
            {
                if (action.source == specification.id && action.type == "drop" && rightArm != null)
                {
                    float lower = Mathf.Clamp01((time - action.start_s) / .4f);
                    rightArm.localRotation = Quaternion.Euler(0, 0, 1.28f * (1 - lower) * Mathf.Rad2Deg);
                }
                if (action.actor != specification.id || time < action.start_s || time >= action.end_s) continue;
                if (action.type == "speak")
                {
                    float elapsed = time - action.start_s;
                    float pulse = .5f + .5f * Mathf.Sin(2 * Mathf.PI * 4 * elapsed);
                    mouth.localScale = new Vector3(.16f, 2 * (.018f + .055f * pulse), .052f);
                    head.localRotation = Quaternion.Euler(-.04f * Mathf.Sin(elapsed * 5) * Mathf.Rad2Deg, 0, 0);
                    rightArm.localRotation = Quaternion.Euler(.3f * Mathf.Rad2Deg, 0,
                        (.3f + .18f * Mathf.Sin(elapsed * 5)) * Mathf.Rad2Deg);
                }
                if (action.type == "bark")
                {
                    float u = (time - action.start_s) / (action.end_s - action.start_s);
                    float pulse = Mathf.Max(0, Mathf.Sin(Mathf.PI * u));
                    jaw.localPosition = new Vector3(0, -.14f - .1f * pulse, -.23f);
                    head.localRotation = Quaternion.Euler(.1f * pulse * Mathf.Rad2Deg, 0, 0);
                    tail.localRotation = Quaternion.Euler(0, 0, -.28f * Mathf.Sin(u * 2 * Mathf.PI) * Mathf.Rad2Deg);
                }
            }
        }

        public ObjectSample Sample(Camera camera, int width, int height)
        {
            float xmin = float.PositiveInfinity, ymin = float.PositiveInfinity;
            float xmax = float.NegativeInfinity, ymax = float.NegativeInfinity;
            bool positiveDepth = true;
            foreach (Renderer renderer in GetComponentsInChildren<Renderer>())
            {
                // Project local mesh corners, avoiding inflated world-axis-aligned bounds.
                Bounds b = renderer.GetComponent<MeshFilter>().sharedMesh.bounds;
                for (int corner = 0; corner < 8; corner++)
                {
                    Vector3 sign = new Vector3((corner & 1) == 0 ? -1 : 1,
                        (corner & 2) == 0 ? -1 : 1, (corner & 4) == 0 ? -1 : 1);
                    Vector3 point = renderer.transform.TransformPoint(b.center + Vector3.Scale(b.extents, sign));
                    Vector3 p = camera.WorldToViewportPoint(point);
                    positiveDepth &= p.z > camera.nearClipPlane;
                    xmin = Mathf.Min(xmin, p.x); xmax = Mathf.Max(xmax, p.x);
                    ymin = Mathf.Min(ymin, p.y); ymax = Mathf.Max(ymax, p.y);
                }
            }
            Quaternion q = transform.rotation;
            return new ObjectSample {
                id = specification.id, type = specification.type,
                position_m = Coordinates.ToSource(transform.position),
                unity_position_m = Coordinates.XYZ(transform.position),
                unity_rotation_quaternion_xyzw = new[] {q.x, q.y, q.z, q.w},
                projected_bbox_xyxy_px = new[] {xmin * width, (1 - ymax) * height, xmax * width, (1 - ymin) * height},
                bounds_inside_frame = positiveDepth && xmin >= 0 && xmax <= 1 && ymin >= 0 && ymax <= 1,
                occlusion_measured = false,
                mouth_height_m = mouth == null ? 0 : mouth.localScale.y,
                jaw_offset_m = jaw == null ? 0 : -.14f - jaw.localPosition.y
            };
        }
    }
}
