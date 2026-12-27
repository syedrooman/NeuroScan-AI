/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        porcelain: '#F7F7F4',
        stone: '#EEEFEA',
        eucalyptus: {
          DEFAULT: '#71847A',
          dark: '#5B6D64',
          light: '#8B9D93',
        },
        sage: {
          DEFAULT: '#DCE3DC',
          soft: '#E7ECE7',
        },
        graphite: {
          DEFAULT: '#343D39',
          muted: '#5D6662',
          subtle: '#7B8480',
        },
        champagne: {
          DEFAULT: '#C4AD91',
          soft: '#EFE8DF',
        },
        hairline: '#E5E6E0',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['Manrope', 'Inter', 'system-ui', 'sans-serif'],
      },
      borderRadius: {
        card: '10px',
        control: '8px',
      },
      boxShadow: {
        subtle: '0 1px 2px rgba(52, 61, 57, 0.04)',
        elevated: '0 6px 20px rgba(52, 61, 57, 0.06)',
      },
    },
  },
  plugins: [],
};
