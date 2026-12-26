"""Synchronized Fly-Wired arcade viewer and reusable headless frame renderer."""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pygame
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from fly_wired.connectome.baselines import (
    DenseMLPPolicy,
    RandomSparsePolicy,
    active_trainable_params,
)
from fly_wired.connectome.circuit import load_circuit
from fly_wired.envs.fly_swatter_env import FlySwatterEnv
from fly_wired.models.bio_net import FlyWiredPolicy

MODELS = ("fly_wired", "random_sparse", "dense")
NAMES = {"fly_wired": "Fly-Wired", "random_sparse": "Random-Sparse", "dense": "Dense MLP"}
COLORS = {
    "fly_wired": (36, 155, 240),
    "random_sparse": (238, 139, 47),
    "dense": (63, 185, 125),
}
ACTION_NAMES = ("CRUISE", "LEFT", "RIGHT", "JUMP")
ACTION_COLORS = (
    (125, 165, 200),
    (56, 189, 248),
    (251, 191, 36),
    (244, 63, 94),
)

# Display normalization caps calibrated to observed seed-11 |h| ranges so
# multi-hop interneuron/DN activity stays readable alongside raw numeric readouts.
BRAIN_GROUPS = (
    # (label, color, display_scale)
    ("LPLC2 L", (34, 211, 238), 0.35),
    ("LPLC2 R", (34, 211, 238), 0.35),
    ("LC4 L", (74, 222, 128), 0.35),
    ("LC4 R", (74, 222, 128), 0.35),
    ("Inter.", (251, 191, 36), 0.045),
    ("DNp01+", (244, 63, 94), 0.035),
)


def _sample_indices(indices: np.ndarray, count: int) -> np.ndarray:
    arr = np.asarray(indices, dtype=int)
    if len(arr) <= count:
        return arr
    pick = np.linspace(0, len(arr) - 1, count).round().astype(int)
    return arr[pick]


def load_policies(seed: int = 11):
    c = load_circuit(ROOT / "data" / "processed")
    dense_target = active_trainable_params(FlyWiredPolicy(c, dale=True))
    result = {}
    for name in MODELS:
        if name == "fly_wired":
            m = FlyWiredPolicy(c, dale=True)
        elif name == "random_sparse":
            m = RandomSparsePolicy(c, seed=seed)
        else:
            m = DenseMLPPolicy(dense_target)
        ckpt = ROOT / "results" / f"{name}_seed{seed}_final.pt"
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        result[name] = (m, c)
    return result


class Arcade:
    def __init__(self, seed: int = 11, width: int = 1440, height: int = 780, headless: bool = False):
        pygame.init()
        self.seed = seed
        self.width = width
        self.height = height
        self.headless = headless
        self.policies = load_policies(seed)

        c = self.policies["fly_wired"][1]
        n = c.neurons
        self.circuit = c
        self.active_counts = {
            "fly_wired": int(active_trainable_params(self.policies["fly_wired"][0])),
            "random_sparse": int(active_trainable_params(self.policies["random_sparse"][0])),
            "dense": int(active_trainable_params(self.policies["dense"][0])),
        }
        self.sparsity_pct = 100.0 * (1.0 - c.n_edges / float(c.n_neurons * c.n_neurons))

        # Precompute neuron index groups and display subsamples (max 14 bars/group).
        dn_priority = list(c.output_groups["DNp01"]) + [
            i for k in ("DNa01", "DNa02", "other_dn") for i in c.output_groups[k]
        ]
        dn_arr = np.asarray(dn_priority, dtype=int)
        in_arr = np.flatnonzero(n.role.to_numpy() == "interneuron")
        self.brain_indices = [
            np.asarray(c.input_groups["LPLC2_left"], dtype=int),
            np.asarray(c.input_groups["LPLC2_right"], dtype=int),
            np.asarray(c.input_groups["LC4_left"], dtype=int),
            np.asarray(c.input_groups["LC4_right"], dtype=int),
            in_arr,
            dn_arr,
        ]
        self.brain_sample_indices = [_sample_indices(idxs, 14) for idxs in self.brain_indices]
        self.dn_p01_indices = np.asarray(c.output_groups["DNp01"], dtype=int)

        self.panel_mode = 3
        self.slow = False
        self.paused = False
        self.sugar = False
        self.blind = False
        self.envs = []
        self.obs = []
        self.infos = []
        self.done = []
        self.returns = []
        self.frame = 0
        self.last_jump = [-99] * 3
        self.squash_frame = [-99] * 3
        self.last_action = [0] * 3
        self.last_probs = [np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32) for _ in MODELS]
        self.last_hidden = np.zeros(c.n_neurons, dtype=np.float32)
        self.brain_peaks = np.zeros(len(BRAIN_GROUPS), dtype=np.float32)
        self.brain_raw_max = np.zeros(len(BRAIN_GROUPS), dtype=np.float32)
        self.brain_drive_hist: list[float] = []
        self.brain_in_hist: list[float] = []
        self.brain_dn_hist: list[float] = []
        self.reset()

        self.surface = pygame.Surface((width, height))
        self.screen = (
            None if headless else pygame.display.set_mode((width, height), pygame.RESIZABLE)
        )
        pygame.display.set_caption("Fly-Wired Arcade | Looming Escape Showdown")
        self.font = pygame.font.SysFont("segoeui", 17, bold=True)
        self.small = pygame.font.SysFont("segoeui", 13)
        self.tiny = pygame.font.SysFont("consolas", 11)
        self.title = pygame.font.SysFont("segoeui", 23, bold=True)

    def _refresh_policy_state(self, idx: int):
        name = MODELS[idx]
        model, _ = self.policies[name]
        inp = self.obs[idx].copy()
        if self.blind:
            inp[:4] = 0.0
        with torch.no_grad():
            logits, _, h = model(torch.as_tensor(inp, dtype=torch.float32).unsqueeze(0))
        probs = torch.softmax(logits.reshape(-1), dim=-1).numpy()
        self.last_probs[idx] = probs
        if idx == 0:
            self.last_hidden = np.abs(h[0].numpy())

    def reset(self):
        self.envs = [
            FlySwatterEnv(swatter_speed=0.018, swatter_count=1, enable_sugar=self.sugar)
            for _ in MODELS
        ]
        self.obs = []
        self.infos = []
        self.done = []
        self.returns = []
        for e in self.envs:
            o, i = e.reset(seed=self.seed)
            self.obs.append(o)
            self.infos.append(i)
            self.done.append(False)
            self.returns.append(0.0)
        self.frame = 0
        self.last_jump = [-99] * 3
        self.squash_frame = [-99] * 3
        self.last_action = [0] * 3
        self.last_probs = [np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32) for _ in MODELS]
        self.brain_peaks[:] = 0.0
        self.brain_raw_max[:] = 0.0
        self.brain_drive_hist.clear()
        self.brain_in_hist.clear()
        self.brain_dn_hist.clear()
        for i in range(len(MODELS)):
            self._refresh_policy_state(i)

    def _update_brain_peaks(self):
        hn = self.last_hidden
        for g_idx, (idxs, (_label, _col, scale)) in enumerate(
            zip(self.brain_indices, BRAIN_GROUPS, strict=True)
        ):
            raw_peak = float(hn[idxs].max())
            self.brain_raw_max[g_idx] = raw_peak
            norm_peak = min(1.0, raw_peak / scale)
            self.brain_peaks[g_idx] = max(norm_peak, float(self.brain_peaks[g_idx]) * 0.90)
        obs = self.obs[0]
        drive = 0.0 if self.blind else float(np.max(obs[:4]))
        self.brain_drive_hist.append(drive)
        self.brain_in_hist.append(float(hn[self.brain_indices[4]].mean()))
        self.brain_dn_hist.append(float(hn[self.dn_p01_indices].max()))

    def step(self):
        self.frame += 1
        for i, name in enumerate(MODELS):
            if self.done[i]:
                continue
            model, _ = self.policies[name]
            inp = self.obs[i].copy()
            if self.blind:
                inp[:4] = 0.0
            with torch.no_grad():
                logits, _, h = model(torch.as_tensor(inp, dtype=torch.float32).unsqueeze(0))
            probs = torch.softmax(logits.reshape(-1), dim=-1).numpy()
            action = int(logits.reshape(-1).argmax(-1).item())
            self.last_action[i] = action
            self.last_probs[i] = probs
            if i == 0:
                self.last_hidden = np.abs(h[0].numpy())
                self._update_brain_peaks()
            did_jump = action == 3 and self.envs[i].cooldown == 0
            if did_jump:
                self.last_jump[i] = self.frame
            self.obs[i], reward, term, trunc, info = self.envs[i].step(action)
            self.returns[i] += reward
            self.infos[i] = info
            self.done[i] = term or trunc
            if self.envs[i].squashed and self.squash_frame[i] < 0:
                self.squash_frame[i] = self.frame

    def draw(self, target=None):
        surf = target or self.surface
        w, h = surf.get_size()
        surf.fill((10, 16, 26))

        header = pygame.Rect(0, 0, w, 60)
        pygame.draw.rect(surf, (15, 25, 41), header)
        pygame.draw.line(surf, (41, 61, 86), (0, 60), (w, 60), 1)
        surf.blit(self.title.render("FLY-WIRED ARCADE", True, (238, 246, 255)), (20, 9))

        flags = [f"seed {self.seed}"]
        if self.paused:
            flags.append("PAUSED")
        if self.slow:
            flags.append("SLOW")
        if self.sugar:
            flags.append("SUGAR")
        if self.blind:
            flags.append("BLINDFOLD")
        flag_text = " | ".join(flags)
        flag_surf = self.tiny.render(flag_text, True, (251, 191, 36) if self.blind else (148, 197, 232))
        surf.blit(flag_surf, (w - flag_surf.get_width() - 20, 16))

        subtitle = (
            "FAFB v783 | synchronized looming-escape policies | "
            "[1/2/3] panels  [Space] pause  [S] slow  [R] restart  [G] sugar  [B] blindfold"
        )
        surf.blit(self.small.render(subtitle, True, (156, 183, 208)), (21, 37))

        visible = [0, 1] if self.panel_mode == 2 else [0, 2] if self.panel_mode == 1 else [0, 1, 2]
        gap = 12
        top = 72
        bottom = 14
        pw = (w - gap * (len(visible) + 1)) // len(visible)
        ph = h - top - bottom
        for col, idx in enumerate(visible):
            x = gap + col * (pw + gap)
            rect = pygame.Rect(x, top, pw, ph)
            pygame.draw.rect(surf, (19, 30, 46), rect, border_radius=12)
            border_col = COLORS[MODELS[idx]] if (idx == 0 and not self.envs[idx].squashed) else (52, 74, 98)
            pygame.draw.rect(surf, border_col, rect, 1, border_radius=12)
            self._draw_panel(surf, rect, idx)

        if self.screen is not None:
            if self.screen.get_size() != surf.get_size():
                self.screen = pygame.display.set_mode(surf.get_size(), pygame.RESIZABLE)
            self.screen.blit(surf, (0, 0))
            pygame.display.flip()
        return surf

    def _draw_panel(self, surf, rect, idx: int):
        name = MODELS[idx]
        x, y = rect.topleft
        w, h = rect.size
        env = self.envs[idx]

        # Header row
        pygame.draw.rect(surf, COLORS[name], (x + 12, y + 10, 5, 34), border_radius=3)
        surf.blit(self.font.render(NAMES[name], True, (240, 246, 252)), (x + 25, y + 8))
        active = self.active_counts[name]
        meta = (
            f"{active:,} active params | {self.sparsity_pct:.2f}% sparse"
            if name != "dense"
            else f"{active:,} active params | dense"
        )
        surf.blit(self.small.render(meta, True, (156, 179, 202)), (x + 25, y + 30))

        # Status badge top right
        if env.squashed:
            badge_text, badge_bg, badge_fg = "SQUASHED", (95, 24, 32), (255, 130, 130)
        elif self.done[idx]:
            badge_text, badge_bg, badge_fg = "SURVIVED", (20, 74, 52), (115, 245, 180)
        else:
            badge_text, badge_bg, badge_fg = "ALIVE", (19, 68, 52), (96, 240, 172)
        bt = self.tiny.render(badge_text, True, badge_fg)
        bw = bt.get_width() + 14
        brect = pygame.Rect(x + w - bw - 12, y + 13, bw, 21)
        pygame.draw.rect(surf, badge_bg, brect, border_radius=6)
        pygame.draw.rect(surf, badge_fg, brect, 1, border_radius=6)
        surf.blit(bt, (brect.x + 7, brect.y + 4))

        # Arena area (uniform height across panels for clean alignment)
        footer_h = 196
        arena_h = max(210, h - 60 - footer_h)
        arena = pygame.Rect(x + 12, y + 56, w - 24, arena_h)
        pygame.draw.rect(surf, (206, 224, 210), arena, border_radius=8)
        for gx in range(1, 6):
            lx = arena.left + gx * arena.width // 6
            pygame.draw.line(surf, (186, 208, 192), (lx, arena.top), (lx, arena.bottom), 1)
        for gy in range(1, 5):
            ly = arena.top + gy * arena.height // 5
            pygame.draw.line(surf, (186, 208, 192), (arena.left, ly), (arena.right, ly), 1)
        pygame.draw.rect(surf, (105, 146, 130), arena, 2, border_radius=8)

        def xy(point):
            return (
                int(arena.left + point[0] * arena.width),
                int(arena.top + point[1] * arena.height),
            )

        # Swatters & expanding shadow
        for sw in env.swatters:
            if not sw["active"]:
                continue
            sx, sy = xy(sw["pos"])
            rad = max(5, int(sw["radius"] * arena.width))
            shadow = pygame.Surface((rad * 4, rad * 4), pygame.SRCALPHA)
            pygame.draw.ellipse(shadow, (220, 46, 46, 60), (0, rad, rad * 4, rad * 2))
            pygame.draw.ellipse(shadow, (220, 46, 46, 90), (rad // 2, rad + rad // 4, rad * 3, rad * 3 // 2), 1)
            surf.blit(shadow, (sx - rad * 2, sy - rad))
            pygame.draw.circle(surf, (176, 44, 48), (sx, sy), max(4, rad // 2))
            pygame.draw.circle(surf, (255, 128, 118), (sx, sy), max(4, rad // 2), 2)

        # Sugar drop
        if env.sugar is not None:
            sgx, sgy = xy(env.sugar)
            pygame.draw.circle(surf, (245, 190, 52), (sgx, sgy), 7)
            pygame.draw.circle(surf, (255, 244, 185), (sgx, sgy), 3)

        # Fly sprite & jump burst trail
        fx, fy = xy(env.fly)
        angle = env.heading
        fwd = np.array([math.cos(angle), math.sin(angle)])
        side = np.array([-fwd[1], fwd[0]])
        jump_age = self.frame - self.last_jump[idx]
        if 0 <= jump_age < 10:
            for k in range(1, 6):
                tx = fx - int(fwd[0] * k * 6)
                ty = fy - int(fwd[1] * k * 6)
                r = max(1, 6 - k)
                pygame.draw.circle(surf, (244, 63, 94) if k <= 2 else (56, 200, 250), (tx, ty), r)
        flap = math.sin(self.frame * 0.9) * 3.5
        for sign in (-1, 1):
            wx = fx + int(side[0] * sign * 8)
            wy = fy + int(side[1] * sign * 8) - int(sign * flap)
            pygame.draw.ellipse(surf, (248, 252, 244), pygame.Rect(wx - 7, wy - 5, 14, 10))
            pygame.draw.ellipse(surf, (140, 165, 160), pygame.Rect(wx - 7, wy - 5, 14, 10), 1)
        end = (fx + int(fwd[0] * 12), fy + int(fwd[1] * 12))
        pygame.draw.line(surf, (24, 42, 54), (fx, fy), end, 4)
        pygame.draw.circle(surf, (30, 50, 62), (fx, fy), 6)
        pygame.draw.circle(surf, COLORS[name], (fx, fy), 3)

        # Squash impact flash ring
        if env.squashed:
            age = max(0, self.frame - self.squash_frame[idx])
            ring_r = 16 + min(18, age * 2)
            pygame.draw.circle(surf, (255, 72, 72), (fx, fy), ring_r, 3)
            if age < 8:
                pygame.draw.circle(surf, (255, 195, 120), (fx, fy), max(4, ring_r - 8), 2)

        if self.blind:
            btag = self.tiny.render("BLINDFOLD: LC4/LPLC2 = 0", True, (255, 220, 120))
            brect = pygame.Rect(arena.left + 8, arena.top + 8, btag.get_width() + 12, 18)
            pygame.draw.rect(surf, (24, 30, 44), brect, border_radius=4)
            surf.blit(btag, (brect.x + 6, brect.y + 3))

        # Stats row (2 compact lines)
        info = self.infos[idx]
        sy = arena.bottom + 8
        line1 = (
            f"step {env.step_count}/{env.max_steps}   "
            f"dodges {info.get('dodges', 0)}/{info.get('encounters', 0)}   "
            f"jumps {info.get('jumps', 0)}"
        )
        line2 = f"return {self.returns[idx]:+.2f}   cooldown {env.cooldown}"
        if env.sugar is not None:
            line2 += "   sugar ON"
        surf.blit(self.small.render(line1, True, (226, 236, 246)), (x + 14, sy))
        surf.blit(self.tiny.render(line2, True, (150, 178, 204)), (x + 14, sy + 19))

        box_rect = pygame.Rect(x + 12, sy + 38, w - 24, max(112, h - (sy - y) - 48))
        if idx == 0:
            self._draw_brain(surf, box_rect)
        else:
            self._draw_action_panel(surf, box_rect, idx)

    def _draw_brain(self, surf, rect):
        pygame.draw.rect(surf, (11, 19, 31), rect, border_radius=8)
        pygame.draw.rect(surf, (49, 77, 108), rect, 1, border_radius=8)

        # Header
        gf_flash = 0 <= (self.frame - self.last_jump[0]) < 8
        hdr = "LIVE BRAIN ACTIVITY | LC4 / LPLC2 -> interneurons -> DNs"
        surf.blit(self.tiny.render(hdr, True, (214, 231, 245)), (rect.x + 8, rect.y + 6))
        if gf_flash:
            ft = self.tiny.render("GF JUMP!", True, (255, 238, 242))
            fr = pygame.Rect(rect.right - ft.get_width() - 18, rect.y + 4, ft.get_width() + 10, 16)
            pygame.draw.rect(surf, (225, 29, 72), fr, border_radius=4)
            surf.blit(ft, (fr.x + 5, fr.y + 2))

        hn = self.last_hidden
        n_groups = len(BRAIN_GROUPS)
        pad = 6
        gap = 5
        top_y = rect.y + 24
        col_w = (rect.width - pad * 2 - gap * (n_groups - 1)) // n_groups
        cell_h = max(46, rect.height - 46)

        for g_idx, (label, color, scale) in enumerate(BRAIN_GROUPS):
            gx = rect.x + pad + g_idx * (col_w + gap)
            box = pygame.Rect(gx, top_y, col_w, cell_h)
            pygame.draw.rect(surf, (17, 29, 44), box, border_radius=5)

            # Subtle baseline grid
            for frac in (0.25, 0.5, 0.75):
                gy = box.bottom - int(box.height * frac)
                pygame.draw.line(surf, (30, 46, 66), (box.left + 2, gy), (box.right - 2, gy), 1)

            # Individual neuron bars
            sample_idxs = self.brain_sample_indices[g_idx]
            all_idxs = self.brain_indices[g_idx]
            vals = hn[sample_idxs]
            n_bars = len(vals)
            inner_w = max(8, box.width - 6)
            bar_gap = 1
            bar_w = max(2, (inner_w - bar_gap * (n_bars - 1)) // n_bars)
            start_x = box.left + (box.width - (n_bars * bar_w + (n_bars - 1) * bar_gap)) // 2
            max_bar_h = box.height - 18

            peak_norm = float(self.brain_peaks[g_idx])
            raw_peak = float(all_idxs.size and hn[all_idxs].max() or 0.0)
            is_gf = g_idx == 5 and gf_flash

            for b_idx, v in enumerate(vals):
                nv = float(np.clip(v / scale, 0.0, 1.0))
                # Ensure tiny baseline ticks remain visible even when quiet.
                bh = max(2, round(nv * max_bar_h))
                bx = start_x + b_idx * (bar_w + bar_gap)
                by = box.bottom - 3 - bh
                if is_gf and b_idx < 2:
                    bcol = (255, 92, 138)
                else:
                    # Brighten active bars cleanly against dark background.
                    mix = 0.35 + 0.65 * nv
                    bcol = (
                        min(255, int(color[0] * mix + (255 - color[0]) * 0.18 * nv)),
                        min(255, int(color[1] * mix + (255 - color[1]) * 0.18 * nv)),
                        min(255, int(color[2] * mix + (255 - color[2]) * 0.18 * nv)),
                    )
                pygame.draw.rect(surf, bcol, (bx, by, bar_w, bh), border_radius=1)

            # Peak-hold marker line
            py = box.bottom - 3 - round(peak_norm * max_bar_h)
            pygame.draw.line(surf, color, (box.left + 3, py), (box.right - 3, py), 1)

            # Sensory drive overlay readout for LPLC2 / LC4, or raw |h| peak for IN / DN
            if g_idx < 4:
                drive = 0.0 if self.blind else float(self.obs[0][g_idx])
                num_text = f"x:{drive:.2f}"
            else:
                num_text = f"{raw_peak:.3f}"
            num_surf = self.tiny.render(num_text, True, color if raw_peak > 0.005 else (130, 152, 175))
            surf.blit(num_surf, (box.left + 3, box.top + 2))

            border_c = (244, 63, 94) if is_gf else (46, 70, 96)
            pygame.draw.rect(surf, border_c, box, 1, border_radius=5)

            lbl_surf = self.tiny.render(label, True, (186, 208, 226))
            surf.blit(lbl_surf, (box.centerx - lbl_surf.get_width() // 2, box.bottom + 3))

    def _draw_action_panel(self, surf, rect, idx: int):
        pygame.draw.rect(surf, (11, 19, 31), rect, border_radius=8)
        pygame.draw.rect(surf, (44, 66, 92), rect, 1, border_radius=8)
        hdr = f"POLICY ACTION PROBS | last: {ACTION_NAMES[self.last_action[idx]]}"
        surf.blit(self.tiny.render(hdr, True, (194, 214, 232)), (rect.x + 8, rect.y + 6))

        probs = self.last_probs[idx]
        top_y = rect.y + 28
        row_h = max(14, (rect.height - 36) // 4)
        bar_x = rect.x + 68
        bar_max_w = max(40, rect.width - 122)

        for a_idx, (label, col) in enumerate(zip(ACTION_NAMES, ACTION_COLORS, strict=True)):
            p = float(probs[a_idx])
            ry = top_y + a_idx * row_h
            is_sel = a_idx == self.last_action[idx] and not self.done[idx]
            lbl_col = (240, 248, 255) if is_sel else (154, 179, 202)
            surf.blit(self.tiny.render(label, True, lbl_col), (rect.x + 10, ry + 1))

            track = pygame.Rect(bar_x, ry + 2, bar_max_w, max(8, row_h - 6))
            pygame.draw.rect(surf, (24, 38, 56), track, border_radius=3)
            fill_w = max(0, round(bar_max_w * np.clip(p, 0.0, 1.0)))
            if fill_w > 0:
                pygame.draw.rect(surf, col, (track.x, track.y, fill_w, track.height), border_radius=3)
            if is_sel:
                pygame.draw.rect(surf, (240, 248, 255), track, 1, border_radius=3)

            pct = self.tiny.render(f"{p * 100:4.1f}%", True, col if is_sel else (142, 168, 192))
            surf.blit(pct, (track.right + 7, ry + 1))

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    self.width = max(900, event.w)
                    self.height = max(560, event.h)
                    self.surface = pygame.Surface((self.width, self.height))
                    self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_1:
                        self.panel_mode = 1
                    elif event.key == pygame.K_2:
                        self.panel_mode = 2
                    elif event.key == pygame.K_3:
                        self.panel_mode = 3
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_s:
                        self.slow = not self.slow
                    elif event.key == pygame.K_r:
                        self.reset()
                    elif event.key == pygame.K_g:
                        self.sugar = not self.sugar
                        self.reset()
                    elif event.key == pygame.K_b:
                        self.blind = not self.blind
                        for i in range(len(MODELS)):
                            self._refresh_policy_state(i)
            if not self.paused and (not self.slow or self.frame % 4 == 0):
                self.step()
            self.draw()
            clock.tick(30 if not self.slow else 15)
        pygame.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=0)
    a = ap.parse_args()
    if a.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    game = Arcade(a.seed, headless=a.headless)
    if a.frames:
        frames = []
        for _ in range(a.frames):
            game.step()
            frames.append(pygame.surfarray.array3d(game.draw()).transpose(1, 0, 2))
        return frames
    game.run()


if __name__ == "__main__":
    main()
