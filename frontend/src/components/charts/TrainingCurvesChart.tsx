import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

interface HistoryPoint {
  epoch: number;
  accuracy: number;
  val_accuracy: number;
  loss: number;
  val_loss: number;
}

export function TrainingCurvesChart({ history }: { history: HistoryPoint[] }) {
  const accuracyData = history.map((h) => ({
    epoch: h.epoch,
    train: Number((h.accuracy * 100).toFixed(2)),
    val: Number((h.val_accuracy * 100).toFixed(2)),
  }));

  const lossData = history.map((h) => ({
    epoch: h.epoch,
    train: Number(h.loss.toFixed(4)),
    val: Number(h.val_loss.toFixed(4)),
  }));

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      <div className="ns-card p-5">
        <h3 className="font-display text-sm font-semibold text-graphite">
          Accuracy Progression (%)
        </h3>
        <p className="mt-0.5 text-xs text-graphite-subtle">
          Training vs. validation accuracy per epoch
        </p>
        <div className="mt-4 h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={accuracyData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E5E6E0" />
              <XAxis
                dataKey="epoch"
                tick={{ fontSize: 11, fill: '#7B8480' }}
                axisLine={{ stroke: '#E5E6E0' }}
                tickLine={false}
              />
              <YAxis
                domain={[0, 100]}
                unit="%"
                tick={{ fontSize: 11, fill: '#7B8480' }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  border: '1px solid #E5E6E0',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Line
                type="monotone"
                dataKey="train"
                name="Training"
                stroke="#343D39"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="val"
                name="Validation"
                stroke="#71847A"
                strokeWidth={2}
                strokeDasharray="4 4"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="ns-card p-5">
        <h3 className="font-display text-sm font-semibold text-graphite">
          Cross-Entropy Loss
        </h3>
        <p className="mt-0.5 text-xs text-graphite-subtle">
          Training vs. validation categorical loss per epoch
        </p>
        <div className="mt-4 h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={lossData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E5E6E0" />
              <XAxis
                dataKey="epoch"
                tick={{ fontSize: 11, fill: '#7B8480' }}
                axisLine={{ stroke: '#E5E6E0' }}
                tickLine={false}
              />
              <YAxis
                tick={{ fontSize: 11, fill: '#7B8480' }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  border: '1px solid #E5E6E0',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Line
                type="monotone"
                dataKey="train"
                name="Training"
                stroke="#343D39"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="val"
                name="Validation"
                stroke="#C4AD91"
                strokeWidth={2}
                strokeDasharray="4 4"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
