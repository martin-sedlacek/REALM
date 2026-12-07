"""A pharmacy pill bottle: amber body with a shoulder, white ribbed cap (sand3d program, mm)."""
import sand3d as s3d


def pill_bottle(d=44, h=78, wall=1.6, cap_h=16):
    profile = s3d.poly([(0, 0), (d / 2 - 1.5, 0), (d / 2, 1.5), (d / 2, h - 6), (d / 2 - 3, h - 3),
                        (d / 2 - 3, h), (0, h)], fillet=[0, 0, 1, 2, 1, 0, 0])
    body = s3d.revolve("body", profile)
    s3d.material(body, "glossy_plastic", color="#b5651d", opacity=0.85)
    cap = s3d.at(s3d.knurl("cap", d + 2, cap_h, pitch=2.0, straight=True), z=h - 8)
    s3d.chamfer(cap, 0.8, edges="top")
    s3d.material(cap, "plastic", color="#f4f4f0")
    return s3d.group("pill_bottle", body, cap)
