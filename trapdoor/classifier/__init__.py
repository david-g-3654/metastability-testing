# Trap classifier: pure logic over trapdoor.series.RunSeries. Never imports trapdoor.sim.
from trapdoor.classifier.classify import Classification, classify
from trapdoor.classifier.config import ClassifierConfig
from trapdoor.series import Label

__all__ = ['ClassifierConfig', 'Classification', 'classify', 'Label']
