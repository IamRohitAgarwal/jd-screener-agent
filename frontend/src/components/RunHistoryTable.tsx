import { Anchor, Badge, Table, Text } from '@mantine/core'
import type { RunSummary } from '../types'

interface RunHistoryTableProps {
  runs: RunSummary[]
  onSelect: (runId: string) => void
}

const STATUS_COLORS: Record<string, string> = {
  pending: 'gray',
  processing: 'blue',
  completed: 'green',
  failed: 'red',
}

export function RunHistoryTable({ runs, onSelect }: RunHistoryTableProps) {
  if (runs.length === 0) {
    return <Text c="dimmed">No past runs yet.</Text>
  }

  return (
    <Table withTableBorder withColumnBorders highlightOnHover>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Run ID</Table.Th>
          <Table.Th>Status</Table.Th>
          <Table.Th>Candidates</Table.Th>
          <Table.Th>Created</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {runs.map((run) => (
          <Table.Tr key={run.id}>
            <Table.Td>
              <Anchor
                size="sm"
                style={{ cursor: 'pointer' }}
                onClick={() => onSelect(run.id)}
              >
                {run.id.slice(0, 8)}…
              </Anchor>
            </Table.Td>
            <Table.Td>
              <Badge color={STATUS_COLORS[run.status] ?? 'gray'} size="sm">
                {run.status}
              </Badge>
            </Table.Td>
            <Table.Td>{run.candidate_count}</Table.Td>
            <Table.Td>
              <Text size="sm">{new Date(run.created_at).toLocaleString()}</Text>
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  )
}
