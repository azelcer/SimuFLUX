import numpy as _np
from scipy.optimize import curve_fit
from functools import partial

def donut(
    x, y,
    center_nm: tuple[float, float],
    fwhm_nm: float,
    # radius_nm: float,
    aspect_ratio: float = 1.,
    angle: float = 0.,
    angular_factor: float = 0.0,
):
    """Calcula una dona en un solo punto.

    TODO: Revisar normalización, etc.
    """
    d = 1.2 * fwhm_nm
    c, s = _np.cos(angle), _np.sin(angle)
    s_x = (x - center_nm[0])
    s_y = (y - center_nm[1])
    r_x = s_x * c - s * s_y
    r_y = s_x * s + c * s_y
    factor = 1
    if angular_factor != 0.0:
        factor = 1 - angular_factor * _np.cos(_np.arctan2(r_y, r_x) / 2)**2
    r = + r_x**2 + (r_y / aspect_ratio)**2
    v = factor * (
        4
        * _np.e
        * _np.log(2)
        * (r / d**2)
        * _np.exp(-4 * _np.log(2) * (r / d**2))
    )
    return v


def d_wrap(
    xy,  # posiciones pattern
    c_x, #
    c_y,
    bkg: float,
    fwhm_nm: float,
    # A: float = 1,
    # radius_nm: float,
    aspect_ratio: float = 1.,
    angle: float = 0.,
    # angular_factor: float = 0.0,
):
    x = xy[:, 0]
    y = xy[:,1]
    rv = donut(x, y, (c_x, c_y), fwhm_nm, aspect_ratio, angle) + bkg
    return rv  / rv.sum()


def est_fit(photonsi, patternpos, L, fwhm, background=0):
    photonsi = (photonsi.ravel()  - background) / len(photonsi)
    pi = photonsi / _np.sum(photonsi)
    p0 = (0, 0, 0.,)# fwhm,)
    bounds = _np.array(
        (
            (-L, -L, 0,),# fwhm * .9,),
            (L, L, _np.sum(pi)/3,)# fwhm *1.1,),
        )
    )
    f = d_wrap
    f = partial(d_wrap, fwhm_nm=fwhm)
    try:
        popt, cov = curve_fit(f, patternpos[:, :2], pi, p0=p0, bounds=bounds)
    except RuntimeError:
        return _np.array([L, ] * 3)
    # print(popt)
    return _np.array(popt[0:2] + [0.])