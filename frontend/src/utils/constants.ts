import type { TumorClass } from '../types';

export const EDUCATIONAL_DISCLAIMER =
  'NeuroScan AI is an academic Computer Vision project developed for educational and research purposes. Its predictions are experimental and must not be used as a substitute for professional medical diagnosis. All results require interpretation by qualified medical professionals.';

export const CLASS_ORDER: TumorClass[] = [
  'Glioma',
  'Meningioma',
  'Pituitary',
  'No Tumor',
];

export const CLASS_DESCRIPTIONS: Record<
  TumorClass,
  {
    short: string;
    detail: string;
    educationalNote: string;
  }
> = {
  Glioma: {
    short: 'Glial cell origin',
    detail:
      'Tumors arising from glial cells within the brain parenchyma, commonly presenting heterogeneous intensity patterns on MRI.',
    educationalNote:
      'In academic MRI datasets, glioma slices frequently show irregular hyperintense or hypointense regions within cerebral tissue.',
  },
  Meningioma: {
    short: 'Meningeal lining origin',
    detail:
      'Tumors originating from the meninges surrounding the brain and spinal cord, typically well-circumscribed near the dural border.',
    educationalNote:
      'Meningioma examples in standard MRI corpora often appear as distinct, extra-axial rounded masses adjacent to cranial boundaries.',
  },
  Pituitary: {
    short: 'Pituitary gland region',
    detail:
      'Growths situated in the sellar region involving the pituitary gland, commonly visualized near the midline base of the brain.',
    educationalNote:
      'Pituitary MRI slices typically emphasize central sellar and suprasellar anatomy with localized contrast variations.',
  },
  'No Tumor': {
    short: 'No detectable lesion pattern',
    detail:
      'Reference MRI scans labeled without visible tumor mass in the source Kaggle dataset.',
    educationalNote:
      'A No Tumor prediction reflects pattern similarity to negative dataset samples and cannot rule out pathology in real clinical scans.',
  },
};

export const CLASS_CHART_COLORS: Record<TumorClass, string> = {
  Glioma: '#5B6D64',
  Meningioma: '#71847A',
  Pituitary: '#C4AD91',
  'No Tumor': '#9FB0A6',
};

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB
export const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png'];
export const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];
