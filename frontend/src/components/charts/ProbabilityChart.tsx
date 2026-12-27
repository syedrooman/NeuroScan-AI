import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ClassProbabilities, TumorClass } from '../../types';
import { CLASS_CHART_COLORS, CLASS_ORDER } from '../../utils/constants';

interface ProbabilityChartProps {
  probabilities: ClassProbabilities;
  predictedClass: TumorClass;
}

export function ProbabilityChart({ probabilities, predictedClass }: ProbabilityChartProps) {
  const data = CLASS_ORDER.map((label) => ({
    name: label,
    probability: Number(((probabilities[label] ?? 0) * 100).toFixed(2)),
    isTop: label === predictedClass,
  }));

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 6, right: 24, left: 10, bottom: 6 }}
        >
          <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#E5E6E0" />
          <XAxis
            type="number"
            domain={[0, 100]}
            unit="%"
            tick={{ fontSize: 11, fill: '#7B8480' }}
            axisLine={{ stroke: '#E5E6E0' }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={88}
            tick={{ fontSize: 12, fill: '#343D39', fontWeight: 500 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: '#EEEFEA', opacity: 0.6 }}
            contentStyle={{
              backgroundColor: '#FFFFFF',
              border: '1px solid #E5E6E0',
              borderRadius: '8px',
              fontSize: '12px',
              color: '#343D39',
              boxShadow: '0 4px 12px rgba(52, 61, 57, 0.06)',
            }}
            formatter={(value: number) => [`${value.toFixed(2)}%`, 'Probability']}
          />
          <Bar dataKey="probability" radius={[0, 6, 6, 0]} barSize={24}>
            {data.map((entry) => (
              <Cell
                key={entry.name}
                fill={
                  entry.isTop
                    ? '#71847A'
                    : CLASS_CHART_COLORS[entry.name as TumorClass] || '#DCE3DC'
                }
                fillOpacity={entry.isTop ? 1 : 0.65}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
