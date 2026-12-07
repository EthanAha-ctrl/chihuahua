"""The MaskedMimic student: its loss terms, its masking, and the prompt the environment builds."""

import unittest

import numpy as np
import torch

from src.components.d_motion_annotation_and_ik.d3_labelled_training import masked_mimic, motions, tracking


class StudentModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dims = {"student": 71 * masked_mimic.HISTORY_STEPS, "privileged": 50,
                     "prompt": masked_mimic.TARGET_FRAMES * masked_mimic.FRAME_FEATURES, "action": 21}
        self.model = masked_mimic.MaskedMimicStudent(self.dims["student"], self.dims["privileged"],
                                                     self.dims["prompt"], self.dims["action"]).eval()

    def inputs(self, batch=8):
        prompt = torch.randn(batch, masked_mimic.TARGET_FRAMES, masked_mimic.FRAME_FEATURES)
        prompt[..., -1] = 1.0  # every frame visible
        return (torch.randn(batch, self.dims["student"]), torch.randn(batch, self.dims["privileged"]),
                prompt.reshape(batch, -1), torch.zeros(batch, masked_mimic.LATENT_DIM))

    def test_kl_matches_torch_distributions(self):
        mu_q, mu_p = torch.randn(5, 64), torch.randn(5, 64)
        lv_q, lv_p = torch.randn(5, 64), torch.randn(5, 64)
        q = torch.distributions.Normal(mu_q, torch.exp(0.5 * lv_q))
        p = torch.distributions.Normal(mu_p, torch.exp(0.5 * lv_p))
        expected = torch.distributions.kl_divergence(q, p).sum(-1)
        torch.testing.assert_close(masked_mimic.kl_divergence(mu_q, lv_q, mu_p, lv_p), expected)
        self.assertEqual(float(masked_mimic.kl_divergence(mu_p, lv_p, mu_p, lv_p).abs().max()), 0.0)

    def test_hidden_frames_do_not_reach_the_prior(self):
        student, privileged, prompt, noise = self.inputs()
        frames = prompt.view(8, masked_mimic.TARGET_FRAMES, -1).clone()
        frames[:, 2, -1] = 0.0  # third frame hidden
        changed = frames.clone()
        changed[:, 2, :-1] = torch.randn_like(changed[:, 2, :-1])
        with torch.no_grad():
            a = self.model.act(student, frames.reshape(8, -1))
            b = self.model.act(student, changed.reshape(8, -1))
            frames[:, 1, 0] += 1.0  # a visible frame does
            c = self.model.act(student, frames.reshape(8, -1))
        torch.testing.assert_close(a, b)
        self.assertGreater(float((a - c).abs().max()), 1.0e-6)

    def test_posterior_is_prior_plus_residual_and_deployment_needs_no_privilege(self):
        student, privileged, prompt, noise = self.inputs()
        with torch.no_grad():
            out = self.model(student, privileged, prompt, noise)
            without = self.model(student, None, prompt, noise)
        self.assertEqual(tuple(out["privileged_action"].shape), (8, 21))
        self.assertNotIn("privileged_action", without)
        torch.testing.assert_close(out["action"], self.model.act(student, prompt))
        decoder_input = out["post_mu"]
        torch.testing.assert_close(out["privileged_action"],
                                   self.model.decode(self.model.student_norm(student), decoder_input))

    def test_kl_schedule(self):
        schedule = masked_mimic.KlSchedule()
        self.assertEqual(schedule(0), 1.0e-4)
        self.assertAlmostEqual(schedule(1250), 1.0e-4 + 0.5 * (1.0e-2 - 1.0e-4))
        self.assertEqual(schedule(10_000), 1.0e-2)


@unittest.skipUnless(torch.cuda.is_available(), "the parallel simulation needs an NVIDIA GPU")
@unittest.skipUnless(motions.library_path("mann").exists(), "needs the MANN library (motions.py --dataset mann)")
class PromptTest(unittest.TestCase):
    def make_env(self, fixed):
        from mjlab.envs import ManagerBasedRlEnv

        cfg = masked_mimic.make_env_cfg(motions.library_path("mann"), (), "hold", "quarter_stall", 16, play=True,
                                        fixed=fixed)
        return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")

    def test_fixed_prompt_masks_and_targets(self):
        feet = tuple(b for b in masked_mimic.CONDITIONABLE_BODIES if b.endswith("_toe_body"))
        fixed = masked_mimic.FixedPrompt(feet, rotation=False, offsets_s=(0.02, 0.1, 0.2, 0.4, 0.8))
        env = self.make_env(fixed)
        env.reset()
        prompt_term = env.command_manager.get_term("prompt")
        motion = env.command_manager.get_term("motion")
        frames = prompt_term.prompt.view(16, masked_mimic.TARGET_FRAMES, -1)
        bodies = frames[..., :-2].reshape(16, masked_mimic.TARGET_FRAMES, len(masked_mimic.CONDITIONABLE_BODIES),
                                          masked_mimic.BODY_FEATURES)
        visible = torch.tensor([b in feet for b in masked_mimic.CONDITIONABLE_BODIES], device="cuda:0")
        # Masks: translation for the feet only, no rotation, every frame visible.
        self.assertTrue(torch.equal(bodies[..., 9] > 0.5, visible.expand(16, 5, -1)))
        self.assertFalse(bool((bodies[..., 10] > 0.5).any()))
        self.assertTrue(bool((frames[..., -1] > 0.5).all()))
        torch.testing.assert_close(frames[..., -2], torch.tensor([0.02, 0.1, 0.2, 0.4, 0.8], device="cuda:0")
                                   .expand(16, -1))
        # Hidden bodies carry zeros.
        self.assertEqual(float(bodies[:, :, ~visible, :9].abs().max()), 0.0)
        # A visible target: the reference foot at that frame, seen from the robot anchor's heading.
        foot = masked_mimic.CONDITIONABLE_BODIES.index(feet[0])
        column = list(motion.cfg.body_names).index(feet[0])
        frame = motion.future_frame(prompt_term.offset_steps[:, 3])
        target = (motion.motion_body_pos_w[frame, column] + env.scene.env_origins).cpu().numpy()
        anchor = motion.robot_anchor_pos_w.cpu().numpy()
        q = motion.robot_anchor_quat_w.cpu().numpy()
        yaw = np.arctan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        dx, dy = target[:, 0] - anchor[:, 0], target[:, 1] - anchor[:, 1]
        expected = np.stack([np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy,
                             target[:, 2] - env.scene.env_origins[:, 2].cpu().numpy()], axis=-1)
        np.testing.assert_allclose(bodies[:, 3, foot, :3].cpu().numpy(), expected, atol=1.0e-5)
        env.close()

    def test_sampled_prompts_cover_the_three_profiles(self):
        env = self.make_env(None)
        prompt_term = env.command_manager.get_term("prompt")
        counts = []
        for _ in range(20):
            prompt_term._resample_command(torch.arange(16, device="cuda:0"))
            counts.append((prompt_term.translation_mask | prompt_term.rotation_mask).sum(-1).cpu())
        counts = torch.cat(counts)
        bodies = len(masked_mimic.CONDITIONABLE_BODIES)
        self.assertTrue(bool((counts == bodies).any()))  # dense
        self.assertTrue(bool(((counts >= 1) & (counts <= 2)).any()))  # sparse
        offsets = prompt_term.offset_steps.float() * env.step_dt
        self.assertTrue(bool((offsets[:, 1:] >= offsets[:, :-1]).all()))
        self.assertLessEqual(float(offsets.max()), masked_mimic.TARGET_FRAMES * masked_mimic.GAP_RANGE_S[1] + 1e-6)
        env.close()


if __name__ == "__main__":
    unittest.main()
