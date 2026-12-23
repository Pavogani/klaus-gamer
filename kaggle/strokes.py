"""One unbroken mouse stroke through several points (build 23).

The base notebook's `drag` knows two points and releases the button at the second, so no reply could draw a
shape with a corner or a curve: "drag A B; drag B C" is two strokes. Found in lab 28 (runekeeper reads a rune from
one press of the button, so it could not score; such chains were sent there in all four held-out labs).
Now `drag` takes any number of points, and a drag that starts exactly where the last one ended goes on with
the button held. A chain straight back (A B; B A) stays two drags. A plain drag is sent as before.
"""

HELPER = '''def add_drag(ops, pts):
    """[klaus 23] Appends a drag through pts, or goes on with the last drag when it ended where this one starts."""
    last = ops[-1] if ops else None
    if last and last['op'] == 'drag' and last['xy2'] == pts[0] and pts[1] != (last.get('via') or [last['xy']])[-1]:
        ops.pop()
        pts = [last['xy'], *last.get('via', []), *pts]
    pts = pts[:40]
    ops.append({'op': 'drag', 'xy': pts[0], 'xy2': pts[-1], **({'via': pts[1:-1]} if len(pts) > 2 else {})})


'''

STROKES = [
    ("def fmt_program(ops):\n", HELPER + "def fmt_program(ops):\n", 2),
    ("                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})\n",
     "                add_drag(ops, [xy(j) for j in range(0, len(nums) - 1, 2)])\n", 2),
    ("""            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")\n""",
     """            out.append('drag ' + ' '.join(f'{x} {y}' for x, y in [o['xy'], *o.get('via', []), o['xy2']]))\n""", 2),
    ("  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release\n",
     "  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release\n"
     "  drag X1 Y1 X2 Y2 X3 Y3 ...  one stroke through all the points with the button held, released at the last: "
     "to draw a shape or a path (8 to 12 points for a circle)\n", 2),
    ("        if o['op'] == 'drag' and t.has('drag'):\n",
     "        if o['op'] == 'drag' and t.has('drag') and not (o.get('via') and t.has('sequence')):\n", 1),
    ("""                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
""", """                pts = [self.pix(p) for p in [o['xy'], *o.get('via', []), o['xy2']]]
                n = 6 if len(pts) == 2 else 4 if len(pts) < 6 else 2          # moves per piece of the stroke
                (x1, y1), (x2, y2) = pts[0], pts[-1]
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                    for j in range(1, n + 1):
                        add([], ['left'], 30, (xa + (xb - xa) * j // n, ya + (yb - ya) * j // n))
""", 1),
]
