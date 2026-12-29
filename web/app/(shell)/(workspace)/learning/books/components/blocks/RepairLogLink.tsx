'use client'

import { Download } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { bookApi } from '@/lib/book-api'

type Props = { bookId: string; pageId: string; blockId: string }

export default function RepairLogLink({ bookId, pageId, blockId }: Props) {
  const { t } = useTranslation()
  return (
    <a
      href={bookApi.repairLogUrl(bookId, pageId, blockId)}
      download
      className="inline-flex h-8 items-center gap-1.5 underline underline-offset-4"
    >
      <Download aria-hidden className="size-3.5" />
      {t('Download repair log')}
    </a>
  )
}
