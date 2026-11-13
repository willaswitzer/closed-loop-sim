"""pygame renderer: center/outer target, cursor, a status line (condition CODE only, never
the condition). Escape returns "quit". Headless tests use SDL_VIDEODRIVER=dummy."""
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

BG, TARGET, CURSOR, TEXT = (20, 20, 24), (60, 160, 90), (240, 240, 240), (150, 150, 160)


class Renderer:
    def __init__(self, workspace_half_cm, fullscreen=True, size=(1000, 1000)):
        pygame.init()
        flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((0, 0) if fullscreen else size, flags)
        w, h = self.screen.get_size()
        self.scale = 0.48 * min(w, h) / workspace_half_cm      # px per cm
        self.cx, self.cy = w // 2, h // 2
        self.font = pygame.font.SysFont(None, 28)
        self.status = ""

    def _px(self, xy):
        return int(self.cx + xy[0] * self.scale), int(self.cy - xy[1] * self.scale)

    @staticmethod
    def events():
        """'quit' on Esc or a window-quit event (window closed, or SIGTERM, which SDL turns into
        one), 'space' on Space, else None (Willa 2026-11-12: every loop handles quit)."""
        out = None
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return "quit"
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                out = "space"
        return out

    @staticmethod
    def discard_events():
        """Drop every queued event (keys pressed during a wait must not act on the next screen)."""
        pygame.event.clear()

    def draw(self, cursor, target, task=None):
        if self.events() == "quit":
            return "quit"
        self.screen.fill(BG)
        (tx, ty), r = target
        pygame.draw.circle(self.screen, TARGET, self._px((tx, ty)), max(2, int(r * self.scale)))
        pygame.draw.circle(self.screen, CURSOR, self._px(cursor), max(3, int(0.5 * self.scale)))
        if self.status:
            self.screen.blit(self.font.render(self.status, True, TEXT), (20, 20))
        pygame.display.flip()
        return None

    def preview(self, view, lines=(), scale=2, marker=None, marker_radius=None):
        """Setup steps only (camera check, fist check; Willa 2026-11-12): the live camera frame
        with the hand landmarks, a HAND DETECTED / NO HAND indicator and instruction lines.
        view = Tracker.preview(). Returns 'quit' (Esc), 'space' (Space) or None. Never called
        by Block (blocks show the cursor display only). marker (Willa 2026-11-12): the setup
        reference in the preview's 0-1 coordinates, drawn as a ring of marker_radius image widths."""
        result = self.events()
        if result == "quit":
            return "quit"
        img, lms = view
        h, w = img.shape[:2]
        surf = pygame.transform.scale(pygame.image.frombuffer(img.tobytes(), (w, h), "RGB"), (w * scale, h * scale))
        x0, y0 = self.cx - w * scale // 2, 70
        self.screen.fill(BG)
        self.screen.blit(surf, (x0, y0))
        if marker is not None:
            mx, my = int(x0 + marker[0] * w * scale), int(y0 + marker[1] * h * scale)
            rad = max(4, int((marker_radius or 0.02) * w * scale))
            pygame.draw.circle(self.screen, (240, 200, 60), (mx, my), rad, 2)
            pygame.draw.line(self.screen, (240, 200, 60), (mx - 6, my), (mx + 6, my), 2)
            pygame.draw.line(self.screen, (240, 200, 60), (mx, my - 6), (mx, my + 6), 2)
        ok = lms is not None
        if ok:
            for lx, ly in lms:
                pygame.draw.circle(self.screen, (80, 220, 120), (int(x0 + lx * w * scale), int(y0 + ly * h * scale)), 4)
        colour = (80, 220, 120) if ok else (230, 80, 80)
        label = self.font.render("HAND DETECTED" if ok else "NO HAND DETECTED", True, colour)
        self.screen.blit(label, (self.cx - label.get_width() // 2, 30))
        for i, line in enumerate(lines):
            t = self.font.render(line, True, CURSOR)
            self.screen.blit(t, (self.cx - t.get_width() // 2, y0 + h * scale + 20 + 32 * i))
        if self.status:
            self.screen.blit(self.font.render(self.status, True, TEXT), (20, self.screen.get_height() - 40))
        pygame.display.flip()
        return result

    def message(self, text, wait_key=True):
        """Full-screen message; with wait_key, blocks until space. Returns 'quit' on Esc or a
        window-quit event (also without wait_key, so polling loops can stop)."""
        while True:
            self.screen.fill(BG)
            for i, line in enumerate(text.split("\n")):
                img = self.font.render(line, True, CURSOR)
                self.screen.blit(img, (self.cx - img.get_width() // 2, self.cy - 60 + 34 * i))
            pygame.display.flip()
            ev = self.events()
            if ev == "quit":
                return "quit"
            if not wait_key or ev == "space":
                return None
            pygame.time.wait(20)

    def message_live(self, text):
        """One frame of a full-screen message that the caller redraws (live setup status, Willa
        2026-11-12). Returns 'quit', 'space' or None, so a polling loop can still take SPACE."""
        self.screen.fill(BG)
        for i, line in enumerate(text.split("\n")):
            img = self.font.render(line, True, CURSOR)
            self.screen.blit(img, (self.cx - img.get_width() // 2, self.cy - 60 + 34 * i))
        pygame.display.flip()
        return self.events()

    def close(self):
        pygame.quit()
