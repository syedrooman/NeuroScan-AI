import type { TumorClass } from '../../types';

interface ConfusionMatrixProps {
  matrix: number[][];
  classNames: TumorClass[];
}

export function ConfusionMatrixGrid({ matrix, classNames }: ConfusionMatrixProps) {
  const maxVal = Math.max(
    1,
    ...matrix.flatMap((row) => row.map((v) => v))
  );

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[440px] border-separate border-spacing-1.5 text-sm">
        <thead>
          <tr>
            <th className="p-2 text-left text-[11px] font-medium uppercase tracking-wider text-graphite-subtle">
              True \ Pred
            </th>
            {classNames.map((name) => (
              <th
                key={name}
                className="p-2 text-center text-xs font-medium text-graphite"
              >
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIdx) => {
            const rowSum = row.reduce((acc, v) => acc + v, 0);
            return (
              <tr key={classNames[rowIdx]}>
                <th className="p-2 text-left text-xs font-medium text-graphite">
                  {classNames[rowIdx]}
                </th>
                {row.map((val, colIdx) => {
                  const intensity = val / maxVal;
                  const isDiag = rowIdx === colIdx;
                  const bg = isDiag
                    ? `rgba(113, 132, 122, ${0.14 + intensity * 0.72})`
                    : val > 0
                    ? `rgba(196, 173, 145, ${0.18 + intensity * 0.52})`
                    : '#F7F7F4';
                  const textColor = isDiag && intensity > 0.55 ? '#FFFFFF' : '#343D39';
                  const pct = rowSum > 0 ? ((val / rowSum) * 100).toFixed(1) : '0.0';

                  return (
                    <td
                      key={`${rowIdx}-${colIdx}`}
                      style={{ backgroundColor: bg, color: textColor }}
                      className="rounded-md border border-hairline/60 px-3 py-3 text-center transition-colors"
                      title={`True: ${classNames[rowIdx]}, Predicted: ${classNames[colIdx]} (${val} samples, ${pct}%)`}
                    >
                      <div className="font-display text-base font-semibold leading-tight">
                        {val}
                      </div>
                      <div className="mt-0.5 text-[11px] opacity-80">{pct}%</div>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
