"""Perturbation name -> fn(EnvSpec, Generator, PlanContext) mutating the spec; its draw order is its spec."""
from realm.environments.perturbations.b_hobj import b_hobj
from realm.environments.perturbations.default import default
from realm.environments.perturbations.sb_noun import sb_noun
from realm.environments.perturbations.sb_vrb import sb_vrb
from realm.environments.perturbations.semantic import s_aff, s_int, s_lang, s_mo, s_prop
from realm.environments.perturbations.v_aug import v_aug
from realm.environments.perturbations.v_bg import v_bg
from realm.environments.perturbations.v_light import v_light
from realm.environments.perturbations.v_sc import v_sc
from realm.environments.perturbations.v_view import v_view
from realm.environments.perturbations.vb_mobj import vb_mobj
from realm.environments.perturbations.vb_pose import vb_pose
from realm.environments.perturbations.vsb_nobj import vsb_nobj

PERTURBATION_FNS = {
    "Default":  default,
    "V-AUG":    v_aug,
    "V-VIEW":   v_view,
    "V-SC":     v_sc,
    "V-LIGHT":  v_light,
    "S-PROP":   s_prop,
    "S-LANG":   s_lang,
    "S-MO":     s_mo,
    "S-AFF":    s_aff,
    "S-INT":    s_int,
    "B-HOBJ":   b_hobj,
    "SB-NOUN":  sb_noun,
    "SB-VRB":   sb_vrb,
    "VB-POSE":  vb_pose,
    "VB-MOBJ":  vb_mobj,
    "VSB-NOBJ": vsb_nobj,
    "V-BG":     v_bg,
}
