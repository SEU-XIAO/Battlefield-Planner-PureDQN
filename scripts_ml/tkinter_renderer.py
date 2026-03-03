import tkinter as tk


class TkinterRenderer:
    def __init__(self, width, height, start, goal, enemies=None, cell_size=20):
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.enemies = enemies or []
        self.cell_size = cell_size

        self.root = tk.Tk()
        self.root.title("Battlefield Planner - Pure DQN")

        self.canvas = tk.Canvas(
            self.root,
            width=self.width * self.cell_size,
            height=self.height * self.cell_size,
            bg="white",
        )
        self.canvas.pack()

        self._draw_grid()
        self._draw_enemy_fov()
        self._draw_cell(self.start, "green")
        self._draw_cell(self.goal, "blue")
        self.agent_rect = None
        self.root.update()

    def _draw_grid(self):
        for i in range(self.width + 1):
            x = i * self.cell_size
            self.canvas.create_line(x, 0, x, self.height * self.cell_size, fill="lightgrey")
        for j in range(self.height + 1):
            y = j * self.cell_size
            self.canvas.create_line(0, y, self.width * self.cell_size, y, fill="lightgrey")

    def _draw_cell(self, pos, color):
        x1 = pos[1] * self.cell_size
        y1 = pos[0] * self.cell_size
        x2 = x1 + self.cell_size
        y2 = y1 + self.cell_size
        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="grey")

    def _draw_enemy_fov(self):
        for enemy in self.enemies:
            ex, ey = enemy["pos"]
            cx = ey * self.cell_size + self.cell_size / 2
            cy = ex * self.cell_size + self.cell_size / 2
            theta = enemy.get("theta", 0.0)
            alpha = enemy.get("alpha", 60.0)

            for zone in enemy.get("detection_zones", []):
                p = float(zone["p"])
                if p >= 0.8:
                    color = "#ff7777"
                elif p >= 0.5:
                    color = "#ffb347"
                else:
                    color = "#ffff66"

                r = float(zone["r"]) * self.cell_size
                self.canvas.create_arc(
                    cx - r,
                    cy - r,
                    cx + r,
                    cy + r,
                    start=theta - alpha / 2.0,
                    extent=alpha,
                    style=tk.PIESLICE,
                    outline="",
                    fill=color,
                )

    def render(self, agent_pos):
        try:
            if not self.root.winfo_exists():
                return
            if self.agent_rect is not None:
                self.canvas.delete(self.agent_rect)
            x1 = agent_pos[1] * self.cell_size + self.cell_size * 0.1
            y1 = agent_pos[0] * self.cell_size + self.cell_size * 0.1
            x2 = x1 + self.cell_size * 0.8
            y2 = y1 + self.cell_size * 0.8
            self.agent_rect = self.canvas.create_rectangle(x1, y1, x2, y2, fill="red")
            self.root.update()
        except Exception:
            return

    def close(self):
        try:
            if self.root.winfo_exists():
                self.root.destroy()
        except Exception:
            pass
