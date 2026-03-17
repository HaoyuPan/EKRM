import enum


class Channel(enum.Enum):
    rgb_red = 'Red'
    rgb_green = 'Green'
    rgb_blue = 'Blue'
    lab_lightness_star = 'Lightness Star'
    lab_a_star = 'A Star'
    lab_b_star = 'B Star'


class Colorspace(enum.Enum):
    rgb = (
        'RGB',
        (Channel.rgb_red, Channel.rgb_green, Channel.rgb_blue)
    )
    lab = (
        'LAB',
        (
            Channel.lab_lightness_star,
            Channel.lab_a_star,
            Channel.lab_b_star
        )
    )

    def __init__(self, name, channels):
        self.label = name
        self.channels = channels


class SaveAs(enum.Enum):
    rgb = 'rgb'
    index = 'index'
    gray = 'gray'
    bit = 'bit'
