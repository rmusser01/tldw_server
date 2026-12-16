import { WorkspaceSkipLink } from '@/components/Common/WorkspaceFrame'
import { WorkspaceTitle } from '@/components/Common/WorkspaceTitle'
import React, { useMemo } from 'react'
import { Button, Tooltip, Typography, theme } from 'antd'
import type { MenuProps } from 'antd'
import { useTranslation } from 'react-i18next'
import { MenuButton } from '@/components/a11y/MenuButton'
import { useMobile } from '@/hooks/useMediaQuery'
import { useTutorialStore } from '@/store/tutorials'
import type { SaveIndicatorState } from './notes-manager-types'
import NotesSaveStatus from './NotesSaveStatus'
import { formatBacklinkIdsTooltip } from './notes-backlink-labels'
import {
  Link2 as LinkIcon,
  Sparkles as SparklesIcon,
  Copy as CopyIcon,
  FileDown as FileDownIcon,
  FilePlus2 as FilePlusIcon,
  Save as SaveIcon,
  Star as StarIcon,
  Trash2 as TrashIcon,
  Eye as EyeIcon,
  Edit3 as EditIcon,
  Columns2 as SplitIcon,
  MessageSquare as MessageSquareIcon,
  MoreHorizontal,
  PanelRight as PanelRightIcon,
  Printer as PrinterIcon,
  ChevronDown as ChevronDownIcon
} from 'lucide-react'

interface NotesEditorHeaderProps {
  title: string
  onEditTitle?: () => void
  selectedId: string | number | null
  backlinkConversationId: string | null
  backlinkConversationLabel: string | null
  backlinkMessageId: string | null
  sourceLinks: Array<{ id: string; label: string }>
  editorDisabled: boolean
  openingLinkedChat: boolean
  editorMode: 'edit' | 'split' | 'preview'
  hasContent: boolean
  canSave: boolean
  saveUnavailableReason?: string | null
  canGenerateFlashcards: boolean
  canCreateStudyPack?: boolean
  canOpenNotesStudio?: boolean
  canExport: boolean
  canDuplicate?: boolean
  canPin?: boolean
  isPinned?: boolean
  templateOptions?: Array<{ id: string; label: string }>
  isSaving: boolean
  canDelete: boolean
  isDirty?: boolean
  saveIndicator?: SaveIndicatorState
  announceSavedStatus?: boolean
  hideInlineRetry?: boolean
  hideSecondaryActions?: boolean
  lastSavedAt?: string | null
  /** Version, last save and server shown in the status pill's tooltip. */
  saveStatusDetail?: string | null
  onOpenLinkedConversation: () => void
  onOpenSourceLink: (sourceId: string, sourceLabel: string) => void
  onApplyTemplate?: (templateId: string) => void
  onDuplicate?: () => void
  onTogglePin?: () => void
  onChangeEditorMode: (mode: 'edit' | 'split' | 'preview') => void
  onCopy: (mode: 'content' | 'markdown') => void
  onGenerateFlashcards: () => void
  onGenerateQuiz?: () => void
  onChatAboutNote?: () => void
  onCreateStudyPack?: () => void
  onOpenNotesStudio?: () => void
  onInsertUploadedAttachment?: () => void
  onExport: (format: 'md' | 'json' | 'print') => void
  onSave: () => void
  onSaveAndNew?: () => void
  onDelete: () => void
  studioBadgeLabel?: string | null
  showInspectorToggle?: boolean
  inspectorId?: string
  inspectorOpen?: boolean
  onToggleInspector?: () => void
  inspectorToggleRef?: React.Ref<HTMLButtonElement>
}

const NotesEditorHeader: React.FC<NotesEditorHeaderProps> = ({
  title,
  onEditTitle,
  selectedId,
  backlinkConversationId,
  backlinkConversationLabel,
  backlinkMessageId,
  sourceLinks,
  editorDisabled,
  openingLinkedChat,
  editorMode,
  hasContent,
  canSave,
  saveUnavailableReason = null,
  canGenerateFlashcards,
  canCreateStudyPack = false,
  canOpenNotesStudio = false,
  canExport,
  canDuplicate = false,
  canPin = false,
  isPinned = false,
  templateOptions = [],
  isSaving,
  canDelete,
  isDirty,
  saveIndicator = 'idle',
  announceSavedStatus,
  hideInlineRetry = false,
  hideSecondaryActions = false,
  lastSavedAt,
  saveStatusDetail = null,
  onOpenLinkedConversation,
  onOpenSourceLink,
  onApplyTemplate,
  onDuplicate,
  onTogglePin,
  onChangeEditorMode,
  onCopy,
  onGenerateFlashcards,
  onGenerateQuiz,
  onChatAboutNote,
  onCreateStudyPack,
  onOpenNotesStudio,
  onInsertUploadedAttachment,
  onExport,
  onSave,
  onSaveAndNew,
  onDelete,
  studioBadgeLabel = null,
  showInspectorToggle = false,
  inspectorId,
  inspectorOpen = false,
  onToggleInspector,
  inspectorToggleRef,
}) => {
  const { t } = useTranslation(['option', 'common'])
  const { token } = theme.useToken()
  const isMobileViewport = useMobile()
  const toolbarButtonSize: 'small' | 'large' = isMobileViewport ? 'large' : 'small'
  const touchTargetClass = isMobileViewport ? 'min-h-[44px]' : undefined
  const touchTargetIconOnlyClass = isMobileViewport ? 'min-h-[44px] min-w-[44px]' : undefined

  const displayTitle =
    selectedId == null
      ? t('option:notesSearch.newNoteTitle', { defaultValue: 'New note' })
      : title ||
        t('option:notesSearch.untitledNote', { defaultValue: 'Untitled note' })
  // Raw ids stay in the tooltip; an unresolved chat reads "Linked chat" (XP-14).
  const conversationDisplayText =
    backlinkConversationLabel ||
    t('option:notesSearch.linkedChatUnresolved', { defaultValue: 'Linked chat' })
  const conversationDebugTooltip =
    backlinkConversationId != null
      ? formatBacklinkIdsTooltip(t, backlinkConversationId, backlinkMessageId)
      : null
  // The editor's save state machine already folds in unsaved edits (NS-06).
  const displayedSaveState = saveIndicator

  const studyMenuItems: MenuProps['items'] = useMemo(() => [
    {
      key: 'notes-studio',
      label: t('option:notesSearch.notesStudioAction', { defaultValue: 'Notes Studio' }),
      icon: (<SparklesIcon className="w-4 h-4" />),
      disabled: !canOpenNotesStudio
    },
    {
      key: 'flashcards',
      label: t('option:notesSearch.generateFlashcardsAction', { defaultValue: 'Generate flashcards' }),
      icon: (<SparklesIcon className="w-4 h-4" />),
      disabled: !canGenerateFlashcards
    },
    ...(onGenerateQuiz
      ? [{
          key: 'generate-quiz',
          label: t('option:notesSearch.generateQuizAction', { defaultValue: 'Generate quiz' }),
          icon: (<SparklesIcon className="w-4 h-4" />),
          disabled: !canGenerateFlashcards
        }]
      : []),
    ...(onCreateStudyPack
      ? [{
          key: 'study-pack',
          label: t('option:notesSearch.createStudyPackAction', { defaultValue: 'Create study pack' }),
          icon: (<SparklesIcon className="w-4 h-4" />),
          disabled: !canCreateStudyPack,
          extra: canCreateStudyPack
            ? undefined
            : t('option:notesSearch.createStudyPackNeedsSave', { defaultValue: 'Save and title first' })
        }]
      : [])
  ], [canCreateStudyPack, canGenerateFlashcards, canOpenNotesStudio, onCreateStudyPack, onGenerateQuiz, t])

  const overflowMenuItems: MenuProps['items'] = useMemo(() => {
    const items: MenuProps['items'] = []

    // --- Editor mode group (mobile only) ---
    if (isMobileViewport) {
      items.push({
        type: 'group' as const,
        label: t('option:notesSearch.overflowGroupEditorMode', { defaultValue: 'View' }),
        children: [
          {
            key: 'mode-edit',
            icon: (<EditIcon className="w-4 h-4" />),
            label: t('option:notesSearch.editModeLabel', { defaultValue: 'Edit' }),
            disabled: editorMode === 'edit',
          },
          {
            key: 'mode-split',
            icon: (<SplitIcon className="w-4 h-4" />),
            label: t('option:notesSearch.splitModeLabel', { defaultValue: 'Split' }),
            disabled: editorMode === 'split',
          },
          {
            key: 'mode-preview',
            icon: (<EyeIcon className="w-4 h-4" />),
            label: t('option:notesSearch.previewModeLabel', { defaultValue: 'Preview' }),
            disabled: editorMode === 'preview',
          },
        ]
      })
    }

    // --- Create group ---
    if (!editorDisabled) {
      const createChildren: MenuProps['items'] = []

      // Below 1280 px the header button hides and this item stands in, so the header fits one row (R2-WRI-02).
      if (onSaveAndNew && (isMobileViewport || !hideSecondaryActions)) {
        createChildren.push({
          key: 'save-and-new',
          label: t('option:notesSearch.saveAndNewAction', { defaultValue: 'Save & new' }),
          icon: (<FilePlusIcon className="w-4 h-4" />),
          disabled: !canSave || isSaving,
          className: 'min-[1440px]:!hidden'
        })
      }

      if (onDuplicate) {
        createChildren.push({
          key: 'duplicate',
          label: t('option:notesSearch.duplicateNoteAction', { defaultValue: 'Duplicate' }),
          icon: (<CopyIcon className="w-4 h-4" />),
          disabled: !canDuplicate
        })
      }

      if (onApplyTemplate && templateOptions.length > 0) {
        createChildren.push({
          key: 'template-submenu',
          label: t('option:notesSearch.templateAction', { defaultValue: 'From Template' }),
          icon: (<FilePlusIcon className="w-4 h-4" />),
          children: templateOptions.map((tpl) => ({
            key: `template-${tpl.id}`,
            label: tpl.label
          }))
        })
      }

      if (createChildren.length > 0) {
        items.push({
          type: 'group' as const,
          label: t('option:notesSearch.overflowGroupCreate', { defaultValue: 'Create' }),
          children: createChildren
        })
      }

      // --- Organize group ---
      const organizeChildren: MenuProps['items'] = []

      if (onTogglePin) {
        organizeChildren.push({
          key: 'pin',
          label: isPinned
            ? t('option:notesSearch.unpinNoteAction', { defaultValue: 'Unpin' })
            : t('option:notesSearch.pinNoteAction', { defaultValue: 'Pin' }),
          icon: (
            <StarIcon
              className={`w-4 h-4 ${isPinned ? 'fill-current text-warn' : ''}`}
            />
          ),
          disabled: !canPin
        })
      }

      if (backlinkConversationId) {
        organizeChildren.push({
          key: 'open-conversation',
          label: t('option:notesSearch.openConversation', {
            defaultValue: 'Open linked conversation'
          }),
          icon: (<LinkIcon className="w-4 h-4" />)
        })
      }

      if (onInsertUploadedAttachment) {
        organizeChildren.push({
          key: 'insert-uploaded-attachment',
          label: t('option:notesSearch.insertUploadedAttachment', {
            defaultValue: 'Insert uploaded attachment'
          }),
          disabled: selectedId == null
        })
      }

      if (organizeChildren.length > 0) {
        items.push({
          type: 'group' as const,
          label: t('option:notesSearch.overflowGroupOrganize', { defaultValue: 'Organize' }),
          children: organizeChildren
        })
      }

      // --- AI group ---
      // Desktop has the study actions in the header's Study menu (R2-TSK-06).
      const aiChildren: MenuProps['items'] = isMobileViewport ? [...studyMenuItems] : []

      if (onChatAboutNote) {
        aiChildren.push({
          key: 'chat-about-note',
          label: t('option:notesSearch.chatAboutNoteAction', {
            defaultValue: 'Chat about this note'
          }),
          icon: (<MessageSquareIcon className="w-4 h-4" />),
          disabled: !hasContent
        })
      }

      if (aiChildren.length > 0) {
        items.push({
          type: 'group' as const,
          label: t('option:notesSearch.overflowGroupAI', { defaultValue: 'AI' }),
          children: aiChildren
        })
      }
    }

    // --- Export group ---
    if (!hideSecondaryActions || canExport || hasContent) {
      items.push({
        type: 'group' as const,
        label: t('option:notesSearch.overflowGroupExport', { defaultValue: 'Export' }),
        children: [
          {
            key: 'copy-submenu',
            label: t('option:notesSearch.toolbarCopyTooltip', { defaultValue: 'Copy' }),
            icon: (<CopyIcon className="w-4 h-4" />),
            disabled: !hasContent,
            children: [
              {
                key: 'copy-content',
                label: t('option:notesSearch.copyModeContentOnly', {
                  defaultValue: 'Content only'
                })
              },
              {
                key: 'copy-markdown',
                label: t('option:notesSearch.copyModeMarkdown', {
                  defaultValue: 'Markdown with title'
                })
              }
            ]
          },
          {
            key: 'export-submenu',
            label: t('option:notesSearch.exportSingleAction', { defaultValue: 'Export' }),
            icon: (<FileDownIcon className="w-4 h-4" />),
            disabled: !canExport,
            children: [
              {
                key: 'export-md',
                label: t('option:notesSearch.exportSingleMd', {
                  defaultValue: 'Markdown (.md)'
                })
              },
              {
                key: 'export-json',
                label: t('option:notesSearch.exportSingleJson', {
                  defaultValue: 'JSON (.json)'
                })
              },
              {
                key: 'export-print',
                label: t('option:notesSearch.exportSinglePrint', {
                  defaultValue: 'Print / Save as PDF'
                }),
                icon: (<PrinterIcon className="w-4 h-4" />)
              }
            ]
          }
        ]
      })
    }

    // --- Danger divider + delete ---
    items.push({ type: 'divider' as const })
    items.push({
      key: 'delete',
      label: t('common:delete', { defaultValue: 'Delete' }),
      icon: (<TrashIcon className="w-4 h-4" />),
      danger: true,
      disabled: !canDelete
    })

    return items
  }, [
    editorDisabled,
    editorMode,
    isMobileViewport,
    canDuplicate,
    canPin,
    isPinned,
    canOpenNotesStudio,
    canGenerateFlashcards,
    canCreateStudyPack,
    canSave,
    canExport,
    canDelete,
    hasContent,
    hideSecondaryActions,
    backlinkConversationId,
    templateOptions,
    onDuplicate,
    onSaveAndNew,
    onApplyTemplate,
    onTogglePin,
    onInsertUploadedAttachment,
    selectedId,
    onChatAboutNote,
    onGenerateQuiz,
    studyMenuItems,
    t
  ])

  const handleOverflowMenuClick: MenuProps['onClick'] = ({ key }) => {
    switch (key) {
      case 'mode-edit':
        onChangeEditorMode('edit')
        break
      case 'mode-split':
        onChangeEditorMode('split')
        break
      case 'mode-preview':
        onChangeEditorMode('preview')
        break
      case 'duplicate':
        onDuplicate?.()
        break
      case 'save-and-new':
        onSaveAndNew?.()
        break
      case 'pin':
        onTogglePin?.()
        break
      case 'open-conversation':
        onOpenLinkedConversation()
        break
      case 'flashcards':
        onGenerateFlashcards()
        break
      case 'chat-about-note':
        onChatAboutNote?.()
        break
      case 'generate-quiz':
        onGenerateQuiz?.()
        break
      case 'study-pack':
        onCreateStudyPack?.()
        break
      case 'notes-studio':
        onOpenNotesStudio?.()
        break
      case 'insert-uploaded-attachment':
        onInsertUploadedAttachment?.()
        break
      case 'copy-content':
        onCopy('content')
        break
      case 'copy-markdown':
        onCopy('markdown')
        break
      case 'export-md':
        onExport('md')
        break
      case 'export-json':
        onExport('json')
        break
      case 'export-print':
        onExport('print')
        break
      case 'delete':
        onDelete()
        break
      default:
        if (key?.startsWith('template-')) {
          onApplyTemplate?.(key.replace('template-', ''))
        }
        break
    }
  }
  return (
    <div className="flex flex-col gap-3 border-b border-border bg-surface px-4 py-3 md:flex-row md:flex-wrap md:items-center md:justify-between">
      <div className="flex min-w-0 flex-col gap-0.5 md:flex-1 md:basis-64">
        <div className="flex flex-wrap items-center gap-2">
          <Typography.Title
            level={2}
            className="!mb-0 max-w-full truncate !text-text"
            style={{ fontSize: token.fontSizeHeading5, lineHeight: token.lineHeightHeading5 }}
          >
            <WorkspaceTitle
              onEdit={editorDisabled ? undefined : onEditTitle}
              editLabel={t('option:notesSearch.editNoteTitle', { defaultValue: 'Edit note title' })}
            >
              {displayTitle}
            </WorkspaceTitle>
          </Typography.Title>
          {studioBadgeLabel ? (
            <span className="rounded-full border border-primary/30 bg-primary/10 px-2 py-0.5 text-caption font-medium text-primary">
              {studioBadgeLabel}
            </span>
          ) : null}
          <NotesSaveStatus
            state={displayedSaveState}
            announceSaved={announceSavedStatus}
            lastSavedAt={lastSavedAt}
            onRetry={onSave}
            hideInlineRetry={hideInlineRetry}
            detail={saveStatusDetail}
          />
        </div>
        {backlinkConversationId && (
          <div className="text-xs text-primary">
            {backlinkConversationLabel
              ? `${t('option:notesSearch.linkedConversation', {
                  defaultValue: 'Linked to conversation'
                })}: `
              : null}
            <Tooltip title={conversationDebugTooltip}>
              <span className="font-medium">{conversationDisplayText}</span>
            </Tooltip>
          </div>
        )}
        {sourceLinks.length > 0 && (
          <div className="mt-1 flex flex-wrap items-center gap-1">
            <span className="text-caption text-text-muted">
              {t('option:notesSearch.linkedSourcesLabel', {
                defaultValue: 'Sources'
              })}
              {':'}
            </span>
            {sourceLinks.map((source) => (
              <Tooltip
                key={`source-link-${source.id}`}
                title={`${t('option:notesSearch.linkedSourceIdLabel', {
                  defaultValue: 'Source node'
                })}: ${source.id}`}
              >
                <Button
                  type="link"
                  size="small"
                  className="!h-auto !px-1 text-xs"
                  onClick={() => onOpenSourceLink(source.id, source.label)}
                  data-testid={`notes-source-link-${source.id.replace(/[^a-z0-9_-]/gi, '_')}`}
                >
                  {source.label}
                </Button>
              </Tooltip>
            ))}
          </div>
        )}
      </div>
      <div
        className={
          isMobileViewport
            ? 'flex w-full flex-wrap items-center justify-start gap-2'
            : 'flex flex-wrap items-center justify-end gap-2 md:ml-auto'
        }
        data-testid="notes-header-actions"
      >
        <Tooltip
          title={
            saveUnavailableReason || (!canSave
              ? t('option:notesSearch.toolbarSaveDisabledTooltip', {
                  defaultValue: 'Add a title or content to save'
                })
              : t('option:notesSearch.toolbarSaveTooltip', {
                  defaultValue: 'Save note (auto-saves after 5 seconds)'
                }))
          }
        >
          <Button
            type={isDirty ? 'primary' : 'default'}
            size={toolbarButtonSize}
            onClick={onSave}
            loading={isSaving}
            disabled={!canSave || isSaving}
            aria-description={saveUnavailableReason || undefined}
            icon={(<SaveIcon className="w-4 h-4" />)}
            className={touchTargetClass}
            aria-label={t('option:notesSearch.toolbarSaveTooltip', {
              defaultValue: 'Save note'
            })}
            data-testid="notes-save-button"
          >
            {t('common:save', { defaultValue: 'Save' })}
          </Button>
        </Tooltip>

        {!isMobileViewport && !hideSecondaryActions && onSaveAndNew ? (
          <Tooltip
            title={
              saveUnavailableReason || (!canSave
                ? t('option:notesSearch.toolbarSaveDisabledTooltip', {
                    defaultValue: 'Add a title or content to save'
                  })
                : t('option:notesSearch.toolbarSaveAndNewTooltip', {
                    defaultValue: 'Save and start another note'
                  }))
            }
          >
            <Button
              size={toolbarButtonSize}
              onClick={onSaveAndNew}
              loading={isSaving}
              disabled={!canSave || isSaving}
              aria-description={saveUnavailableReason || undefined}
              icon={(<FilePlusIcon className="w-4 h-4" />)}
              className={`${touchTargetClass} max-[1439px]:!hidden`}
              data-testid="notes-save-and-new-button"
            >
              {t('option:notesSearch.saveAndNewAction', { defaultValue: 'Save & new' })}
            </Button>
          </Tooltip>
        ) : null}

        {/* Editor mode toggle - visible on desktop, hidden on mobile */}
        {!isMobileViewport && (
          <div
            className="inline-flex items-center gap-1 rounded-md border border-border p-0.5"
            role="group"
            aria-label={t('option:notesSearch.editorModeGroup', {
              defaultValue: 'Editor mode'
            })}
          >
            <Tooltip
              title={t('option:notesSearch.toolbarEditModeTooltip', {
                defaultValue: 'Write markdown content'
              })}
            >
              <Button
                size={toolbarButtonSize}
                type={editorMode === 'edit' ? 'primary' : 'text'}
                onClick={() => onChangeEditorMode('edit')}
                icon={(<EditIcon className="w-4 h-4" />)}
                className={touchTargetClass}
                aria-pressed={editorMode === 'edit'}
                aria-label={t('option:notesSearch.editModeLabel', {
                  defaultValue: 'Edit'
                })}
              >
                {t('option:notesSearch.editModeLabel', {
                  defaultValue: 'Edit'
                })}
              </Button>
            </Tooltip>
            <Tooltip
              title={t('option:notesSearch.toolbarSplitModeTooltip', {
                defaultValue: 'Show editor and preview together'
              })}
            >
              <Button
                size={toolbarButtonSize}
                type={editorMode === 'split' ? 'primary' : 'text'}
                onClick={() => onChangeEditorMode('split')}
                icon={(<SplitIcon className="w-4 h-4" />)}
                className={touchTargetClass}
                aria-pressed={editorMode === 'split'}
                aria-label={t('option:notesSearch.splitModeLabel', {
                  defaultValue: 'Split'
                })}
              >
                {t('option:notesSearch.splitModeLabel', {
                  defaultValue: 'Split'
                })}
              </Button>
            </Tooltip>
            <Tooltip
              title={t('option:notesSearch.toolbarPreviewTooltip', {
                defaultValue: 'Preview rendered Markdown'
              })}
            >
              <Button
                size={toolbarButtonSize}
                type={editorMode === 'preview' ? 'primary' : 'text'}
                onClick={() => onChangeEditorMode('preview')}
                icon={(<EyeIcon className="w-4 h-4" />)}
                className={touchTargetClass}
                aria-pressed={editorMode === 'preview'}
                aria-label={t('option:notesSearch.previewModeLabel', {
                  defaultValue: 'Preview'
                })}
              >
                {t('option:notesSearch.previewModeLabel', {
                  defaultValue: 'Preview'
                })}
              </Button>
            </Tooltip>
          </div>
        )}

        {!isMobileViewport && !hideSecondaryActions ? (
          <MenuButton menu={{ items: studyMenuItems, onClick: handleOverflowMenuClick }}>
            {(triggerProps) => (
              <Button
                {...triggerProps}
                size={toolbarButtonSize}
                className="whitespace-nowrap"
                data-testid="notes-study-menu-button"
              >
                {t('option:notesSearch.studyMenuLabel', { defaultValue: 'Study' })}
                <ChevronDownIcon className="w-3 h-3" aria-hidden="true" />
              </Button>
            )}
          </MenuButton>
        ) : null}

        {showInspectorToggle && onToggleInspector ? (
          <Tooltip
            title={
              inspectorOpen
                ? t('option:notesSearch.inspectorHideTooltip', { defaultValue: 'Hide inspector' })
                : t('option:notesSearch.inspectorShowTooltip', { defaultValue: 'Show inspector' })
            }
          >
            <Button
              size={toolbarButtonSize}
              type={inspectorOpen ? 'primary' : 'default'}
              icon={<PanelRightIcon className="w-4 h-4" />}
              className={touchTargetIconOnlyClass}
              aria-expanded={inspectorOpen}
              aria-controls={inspectorOpen ? inspectorId : undefined}
              aria-label={t('option:notesSearch.inspectorToggleAria', {
                defaultValue: 'Toggle note inspector'
              })}
              data-testid="notes-inspector-toggle"
              ref={inspectorToggleRef}
              onClick={onToggleInspector}
            />
          </Tooltip>
        ) : null}

        {showInspectorToggle && inspectorOpen && inspectorId && (
          <WorkspaceSkipLink
            targetId={inspectorId}
            label={t('option:notesSearch.skipToInspector', { defaultValue: 'Skip to note inspector' })}
          />
        )}

        {/* Overflow "More actions" menu */}
        <MenuButton
          menu={{
            items: overflowMenuItems,
            onClick: handleOverflowMenuClick,
            triggerSubMenuAction: 'click'
          }}
        >
          {(triggerProps) => (
            <Tooltip
              title={t('option:notesSearch.moreActionsTooltip', {
                defaultValue: 'More actions'
              })}
            >
              <Button
                {...triggerProps}
                size={toolbarButtonSize}
                icon={(<MoreHorizontal className="w-4 h-4" />)}
                className={touchTargetIconOnlyClass}
                aria-label={t('option:notesSearch.moreActionsTooltip', {
                  defaultValue: 'More actions'
                })}
                data-testid="notes-overflow-menu-button"
                onClick={() => {
                  useTutorialStore.getState().endTutorial()
                }}
              />
            </Tooltip>
          )}
        </MenuButton>
      </div>
    </div>
  )
}

export default NotesEditorHeader
