using UnityEngine;

namespace SyntheticVideo
{
    // The same fixed-frame controller drives batch export and saved-scene Play mode.
    public class SyntheticClipPlayer : MonoBehaviour
    {
        public DatasetSpec specification;
        public ClipSpec clip;
        public SyntheticActor[] actors;
        public Camera datasetCamera;
        public bool loop = true;
        public int substepsPerFrame = 8;
        private int currentFrame = -1;
        private float accumulator;
        private bool previousAutoSimulation;
        private bool ownsPhysics;

        private void Start()
        {
            if (!Application.isPlaying) return;
            ResetSimulation();
            EvaluateFrame(0);
        }

        [ContextMenu("Restart five-second clip")]
        public void ResetSimulation()
        {
            if (!ownsPhysics) { previousAutoSimulation = Physics.autoSimulation; ownsPhysics = true; }
            Physics.autoSimulation = false;
            Physics.gravity = new Vector3(0, -9.81f, 0);
            currentFrame = -1;
            accumulator = 0;
            foreach (SyntheticActor actor in actors) actor.ResetActor();
            Physics.SyncTransforms();
        }

        private void ReleaseAt(float time)
        {
            foreach (ActionSpec action in clip.actions)
            {
                if (action.type != "drop" || time + 0.000001f < action.start_s) continue;
                foreach (SyntheticActor actor in actors)
                {
                    if (actor.specification.id != action.actor || actor.released) continue;
                    actor.released = true;
                    actor.body.isKinematic = false;
                    actor.body.velocity = Vector3.zero;
                    actor.body.angularVelocity = Vector3.zero;
                    actor.body.WakeUp();
                }
            }
        }

        public void EvaluateFrame(int frame)
        {
            if (frame != currentFrame + 1) throw new System.InvalidOperationException("Evaluate frames in sequence, starting at 0");
            float step = 1f / (specification.fps * substepsPerFrame);
            if (frame > 0)
            {
                float previousTime = (frame - 1f) / specification.fps;
                for (int substep = 0; substep < substepsPerFrame; substep++)
                {
                    ReleaseAt(previousTime + substep * step);
                    Physics.Simulate(step);
                }
            }
            float time = frame / (float)specification.fps;
            ReleaseAt(time);
            foreach (SyntheticActor actor in actors) actor.ApplyPose(time, clip.actions);
            Physics.SyncTransforms();
            currentFrame = frame;
        }

        private void Update()
        {
            if (!Application.isPlaying || specification == null || actors == null) return;
            accumulator += Time.deltaTime;
            float frameStep = 1f / specification.fps;
            while (accumulator >= frameStep)
            {
                accumulator -= frameStep;
                if (currentFrame + 1 >= specification.fps * specification.duration_s)
                {
                    if (!loop) return;
                    float remainder = accumulator;
                    ResetSimulation();
                    accumulator = remainder;
                    EvaluateFrame(0);
                }
                else EvaluateFrame(currentFrame + 1);
            }
        }

        public void RestorePhysics()
        {
            if (ownsPhysics) { Physics.autoSimulation = previousAutoSimulation; ownsPhysics = false; }
        }

        private void OnDisable() { RestorePhysics(); }
    }
}
