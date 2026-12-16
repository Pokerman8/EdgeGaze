# Third-party components

This source tree retains the original attribution notices in adapted code.

- The detector, encoder, and training infrastructure derive from EdgeCrafter
  and its RT-DETR, DEIM and D-FINE lineage. See [EdgeCrafter license](licenses/EdgeCrafter.txt)
  and individual source notices.
- The gaze input and metric utilities include code adapted from the third-party
  human-gaze-target-detection-transformer implementation. See [its license](licenses/HGTTR.txt).
- The validation lists and parts of the evaluation methodology follow GazeHTA.
  Validation lists are external inputs; they are not redistributed here.
- The saliency, object and auxiliary head preparation tools interface with external
  DeepGaze, Co-DETR and YOLOv5-CrowdHuman projects. Obtain those projects and
  their weights separately, under their respective terms.

The bundled license texts apply to their respective upstream components, not
to the repository as a whole. No dataset or checkpoint rights are granted here.
