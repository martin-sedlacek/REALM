"""A small ceramic serving bowl with a foot ring: a concave receiver (sand3d program, mm)."""
import sand3d as s3d


def serving_bowl(d=150, h=60, wall=4, foot_d=70, foot_h=6):
    outer = s3d.poly([(0, 0), (foot_d / 2, 0), (foot_d / 2, foot_h),
                      s3d.spline([(foot_d / 2 + 4, foot_h + 2), (d / 2 - 8, h * 0.6), (d / 2, h)]),
                      (d / 2 - wall, h),
                      s3d.spline([(d / 2 - wall - 8, h * 0.62), (foot_d / 2, foot_h + wall + 2)]),
                      (0, foot_h + wall)])
    bowl = s3d.revolve("bowl", outer)
    s3d.fillet(bowl, 1.2, edges="all")
    s3d.material(bowl, "ceramic", color="#3c6e9e")
    return bowl
