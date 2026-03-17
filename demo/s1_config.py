from pathlib import Path

from ekrm import EKRM


class DemoApplication(EKRM):
    groups = (
        EKRM.Group(name='other', index=1, color='#8ECFC9'),
        EKRM.Group(name='feldspar', index=2, color='#FA7F6F'),
        EKRM.Group(name='quartz', index=3, color='#FFBE7A'),
        EKRM.Group(name='biotite', index=4, color='#999999'),
    )


app = DemoApplication(Path(__file__).parent / 'befast-granite.jpg')
