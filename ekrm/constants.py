import enum


class Channel(enum.Enum):
    r = 'Red'
    g = 'Green'
    b = 'Blue'
    l = 'Lightness Star'
    a = 'A Star'
    b_ = 'B Star'


class Colorspace(enum.Enum):
    rgb = (
        'RGB',
        (Channel.r, Channel.g, Channel.b)
    )
    lab = (
        'LAB',
        (Channel.l, Channel.a, Channel.b_)
    )

    def __init__(self, name, chs):
        self.label = name
        self.chs = chs


class SaveAs(enum.Enum):
    rgb = 'rgb'
    idx = 'index'
    gray = 'gray'
    bit = 'bit'
