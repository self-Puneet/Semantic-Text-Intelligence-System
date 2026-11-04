import type { SearchResultItem } from "../types";
import { Badge, ScoreBar } from "./ui";

export default function ResultCard({
  result,
  maxScore,
  onClick,
}: {
  result: SearchResultItem;
  maxScore: number;
  onClick?: () => void;
}) {
  const author = result.metadata?.author_display_name as string | undefined;
  const topWeights = Object.entries(result.topic_weights ?? {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);

  return (
    <div
      onClick={onClick}
      className="cursor-pointer rounded-lg border border-stone-200 bg-stone-50 p-3 transition-colors hover:border-stone-300 hover:bg-white"
    >
      <div className="mb-1 flex flex-wrap items-center gap-2 text-[11px] text-stone-500">
        <Badge>{result.document_id}</Badge>
        {author && <Badge variant="author">by {author}</Badge>}
        <span>score {result.score.toFixed(3)}</span>
        {topWeights.map(([k, v]) => (
          <span key={k} className="text-stone-400">
            {k}:{v.toFixed(2)}
          </span>
        ))}
      </div>
      <p className="line-clamp-3 text-sm leading-snug text-stone-800">{result.evidence}</p>
      <ScoreBar value={maxScore > 0 ? result.score / maxScore : 0} />
    </div>
  );
}
