"""Shared print palette for the Biot figures. Interpolate colours, never data."""
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex

TEAL, MINT = "#2E7271", "#84B8B6"
GOLD, SAND = "#CEA243", "#EBCB92"
ROSE, BLUSH = "#AE817E", "#DCC2C3"
GRAY = "#BEBEBE"
INK, EDGE = "#171717", "#515151"

def scale(name, stops):
    return LinearSegmentedColormap.from_list(name, stops, N=513)


def mix(base, accent, weight):
    return to_hex([(1-weight)*x+weight*y for x,y in zip(to_rgb(base),to_rgb(accent))])

# Derive light fills and dark linework from the same inks. White is reserved
# for the paper and the neutral region of signed fields.
PAPER=mix("white", SAND, .12)
DEEP=mix(TEAL, INK, .29)
CLAY=mix(ROSE, INK, .27)
OCHRE=mix(GOLD, ROSE, .22)
FINE=mix(GRAY,"white",.54)
WARM=mix(SAND, BLUSH, .42)
COOL=mix(MINT, "white", .50)
AMPLITUDE=scale("amplitude", [(0.,PAPER),(.16,mix(SAND,"white",.16)),
    (.38,mix(SAND,MINT,.51)),(.56,MINT),(.8,TEAL),(1.,DEEP)])
SIGNED=scale("signed", [(0.,CLAY),(.175,ROSE),(.355,BLUSH),(.5,PAPER),
    (.625,COOL),(.735,MINT),(.90,TEAL),(1.,DEEP)])
MATERIAL=scale("material",[(0.,mix(CLAY,INK,.18)),(.32,ROSE),(.58,OCHRE),
    (.79,SAND),(1.,PAPER)])
DISPLACEMENT=scale("displacement",[(0.,mix(DEEP,INK,.5)),(.15,DEEP),
    (.29,TEAL),(.53,MINT),(.67,mix(MINT,SAND,.57)),(.80,SAND),(1.,PAPER)])
DEVIATION=scale("deviation",[(0.,mix("white",SAND,.07)),(.29,SAND),
    (.52,mix(GOLD,ROSE,.17)),(.76,mix(ROSE,CLAY,.35)),(1.,mix(CLAY,INK,.50))])
ERROR=scale("error", [(0.,PAPER),(.28,SAND),(.49,OCHRE),(.73,ROSE),(1.,CLAY)])
