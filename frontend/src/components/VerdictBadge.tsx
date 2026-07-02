import { Badge } from '@mantine/core'

const COLORS: Record<string, string> = {
  Strong: 'green',
  Moderate: 'yellow',
  Weak: 'red',
}

interface VerdictBadgeProps {
  verdict: string | null
}

export function VerdictBadge({ verdict }: VerdictBadgeProps) {
  if (!verdict) return null
  return <Badge color={COLORS[verdict] ?? 'gray'}>{verdict}</Badge>
}
