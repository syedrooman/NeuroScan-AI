import { DisclaimerBanner } from '../components/common/DisclaimerBanner';
import { SectionHeader } from '../components/common/SectionHeader';

export function AboutPage() {
  return (
    <div className="space-y-6">
      <SectionHeader
        title="About NeuroScan AI"
        subtitle="Intelligent Brain Tumor Classification and Explainable MRI Analysis Using Computer Vision."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="ns-card space-y-5 p-6 lg:col-span-8">
          <section>
            <h2 className="font-display text-base font-semibold text-graphite">
              Project Overview &amp; Problem Statement
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-graphite-muted">
              Brain tumors present diverse morphological characteristics across magnetic
              resonance imaging (MRI) slices, making manual classification a complex,
              specialized task. NeuroScan AI is an individual academic Computer Vision
              project that investigates how a lightweight, custom-built Convolutional
              Neural Network (CNN) classifies brain MRI scans across four categories—Glioma,
              Meningioma, Pituitary, and No Tumor—while providing spatial explainability
              through Gradient-weighted Class Activation Mapping (Grad-CAM).
            </p>
          </section>

          <section>
            <h2 className="font-display text-base font-semibold text-graphite">
              Academic Objectives
            </h2>
            <ul className="mt-2 space-y-1.5 text-sm leading-relaxed text-graphite-muted">
              <li>• Implement a reproducible OpenCV and NumPy preprocessing pipeline shared between training and inference.</li>
              <li>• Design, train, and evaluate a custom four-block CNN in TensorFlow/Keras without external pretrained backbones.</li>
              <li>• Estimate normalized four-class probability distributions via softmax output activation.</li>
              <li>• Produce genuine post-hoc explanations with TensorFlow GradientTape and Grad-CAM overlays.</li>
              <li>• Deliver a privacy-preserving, fully local research web application with PDF report export.</li>
            </ul>
          </section>

          <section>
            <h2 className="font-display text-base font-semibold text-graphite">
              Methodology &amp; Computer Vision Concepts
            </h2>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {[
                {
                  title: 'Digital Image Preprocessing',
                  body: 'Uploaded MRI scans are validated via magic-byte decoding, converted to grayscale luminance, resized to 224×224 pixels, enhanced via optional intensity standardization, and scaled to [0, 1].',
                },
                {
                  title: 'Feature Extraction (CNN)',
                  body: 'Four sequential convolutional blocks (32, 64, 128, 256 filters) with ReLU activations, batch normalization, and max pooling extract hierarchical edge, texture, and structural representations.',
                },
                {
                  title: 'Multiclass Classification',
                  body: 'Global average pooling reduces spatial overfitting prior to dropout regularization and a 4-unit softmax dense head generating class probability estimates.',
                },
                {
                  title: 'Explainable AI (Grad-CAM)',
                  body: 'Gradients of the predicted class score are computed with respect to the final convolutional feature maps via GradientTape, globally pooled into weights, combined via ReLU, and rendered using a JET colormap.',
                },
              ].map((item) => (
                <div
                  key={item.title}
                  className="rounded-control border border-hairline bg-stone/50 p-4"
                >
                  <h3 className="font-display text-sm font-semibold text-graphite">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-graphite-muted">
                    {item.body}
                  </p>
                </div>
              ))}
            </div>
          </section>

          <section>
            <h2 className="font-display text-base font-semibold text-graphite">
              Known Limitations
            </h2>
            <ul className="mt-2 space-y-1.5 text-sm leading-relaxed text-graphite-muted">
              <li>• Trained on curated 2D Kaggle MRI slices rather than 3D volumetric DICOM hospital studies.</li>
              <li>• Not validated against clinical cohorts, scanner protocols, or multi-center pathology datasets.</li>
              <li>• Grad-CAM highlights relative gradient influence and does not represent clinically verified tumor segmentation or precise boundaries.</li>
              <li>• Out-of-distribution images (non-MRI photos, heavy artifacts, corrupted scans) may yield misleading softmax scores.</li>
            </ul>
          </section>
        </div>

        <div className="flex flex-col gap-5 lg:col-span-4">
          <div className="ns-card p-5">
            <h2 className="font-display text-base font-semibold text-graphite">
              Technology Stack
            </h2>
            <dl className="mt-3 divide-y divide-hairline text-xs">
              {[
                ['Frontend', 'React 18, TypeScript, Vite, Tailwind CSS'],
                ['Charts & Icons', 'Recharts, Lucide React'],
                ['Backend API', 'Python, FastAPI, Uvicorn, Pydantic'],
                ['Computer Vision', 'OpenCV, Pillow, NumPy'],
                ['Deep Learning', 'TensorFlow, Keras (Custom CNN)'],
                ['Explainability', 'TensorFlow GradientTape, Grad-CAM'],
                ['Evaluation', 'Scikit-learn, Matplotlib, Seaborn'],
                ['Reporting', 'ReportLab (Local PDF Generation)'],
              ].map(([k, v]) => (
                <div key={k} className="py-2.5">
                  <dt className="font-medium text-graphite">{k}</dt>
                  <dd className="mt-0.5 text-graphite-muted">{v}</dd>
                </div>
              ))}
            </dl>
          </div>

          <div className="ns-card-muted p-5">
            <h3 className="font-display text-sm font-semibold text-graphite">
              Dataset Attribution
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-graphite-muted">
              Brain Tumor MRI Dataset by Masoud Nickparvar (Kaggle), organized into
              Training and Testing splits across four categories: glioma, meningioma,
              pituitary, and notumor.
            </p>
          </div>
        </div>
      </div>

      <DisclaimerBanner />
    </div>
  );
}
