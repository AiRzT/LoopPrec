"""Three miniature cutaways for the editable schematic of standard-grid inference.

Use the same load, sample mask, camera and colour limits as Figs. 1, 3 and 4.
The material panel depicts one of the 13 inputs. Neither solution panel is a
network activation. Both come from the harmonic K=20 FGMRES calculation.
"""
from matplotlib import colors
from plot_primary_fields import cutaway, plt, MM, STYLE
from plot_geometry import conductivity
from matched_fields import OUT, pair_fields
import paper_palette as p
import numpy as np

def draw():
    case, coords, soil, pressure, displacement, _ = list(pair_fields())[2]
    assert round(case["k_contrast"]) == 840
    mat, logk = conductivity(case)
    for name, axes, mask, field, palette, limits in [
        ("material",mat,np.ones_like(logk,bool),logk,p.DISPLACEMENT,(-5.5,-2.5)),
        ("pressure",coords,soil,pressure[1],p.SIGNED,(-1.,1.)),
        ("displacement",coords,soil,displacement[1],p.DISPLACEMENT,(0.,11.))]:
        fig = plt.figure(figsize=(48*MM,22*MM))
        ax = fig.add_axes([0,0,1,1])
        cutaway(ax,case,axes,mask,field,palette,colors.Normalize(*limits))
        fig.savefig(OUT/f"scheme_{name}.pdf", dpi=600, transparent=True,
                    metadata={"CreationDate":None})
        plt.close(fig)

if __name__ == "__main__":
    with plt.rc_context(STYLE):
        draw()
