import { useState } from 'react';
import {
  ALLOWED_EXTENSIONS,
  ALLOWED_MIME_TYPES,
  MAX_UPLOAD_BYTES,
} from '../utils/constants';

export interface SelectedImage {
  file: File;
  previewUrl: string;
  width: number;
  height: number;
}

export function useImageUpload() {
  const [selected, setSelected] = useState<SelectedImage | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  const validateAndLoad = (file: File) => {
    setValidationError(null);

    const lowerName = file.name.toLowerCase();
    const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    const hasAllowedMime =
      file.type === '' || ALLOWED_MIME_TYPES.includes(file.type.toLowerCase());

    if (!hasAllowedExt || !hasAllowedMime) {
      setValidationError(
        'Unsupported file format. Please upload a valid JPEG (.jpg, .jpeg) or PNG (.png) MRI image.'
      );
      return;
    }

    if (file.size === 0) {
      setValidationError('The selected file is empty.');
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setValidationError('File exceeds the 10 MB maximum upload size.');
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      if (selected?.previewUrl) {
        URL.revokeObjectURL(selected.previewUrl);
      }
      setSelected({
        file,
        previewUrl: objectUrl,
        width: img.naturalWidth,
        height: img.naturalHeight,
      });
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setValidationError(
        'This file could not be decoded as a valid image. Please select a readable JPEG or PNG MRI scan.'
      );
    };
    img.src = objectUrl;
  };

  const clearImage = () => {
    if (selected?.previewUrl) {
      URL.revokeObjectURL(selected.previewUrl);
    }
    setSelected(null);
    setValidationError(null);
  };

  return {
    selected,
    validationError,
    setValidationError,
    validateAndLoad,
    clearImage,
  };
}
