import React from "react"
import {
  Button,
  Card,
  Empty,
  Input,
  InputNumber,
  Modal,
  Select,
  Space,
  Switch,
  Tag,
  Typography
} from "antd"
import { Copy, Edit3, Plus, RefreshCw, Trash2 } from "lucide-react"
import { Alert as DesignSystemAlert } from "@/components/ui/primitives"
import type {
  LlamacppAsset,
  LlamacppAssetsResponse,
  LlamacppPortPolicy,
  LlamacppProfile,
  LlamacppProfileCreateRequest,
  LlamacppProfileMode,
  LlamacppProfileUpdateRequest
} from "@/types/llamacpp-admin"

const { Text } = Typography
const { TextArea } = Input

const PROFILE_MODES: LlamacppProfileMode[] = [
  "chat",
  "vision",
  "embedding",
  "rerank",
  "server_generic"
]

const PORT_POLICIES: LlamacppPortPolicy[] = ["explicit", "autoselect"]
const SERVER_ARGS_SERIALIZATION_ERROR =
  "Saved server args could not be displayed. Re-enter server args before saving."

type FormMode = "create" | "edit" | "duplicate"

interface LlamacppProfilesPanelProps {
  profiles: LlamacppProfile[]
  assets: LlamacppAssetsResponse | null
  loading?: boolean
  savingProfileId?: string | null
  error?: string | null
  onRefresh: () => void
  onCreate: (payload: LlamacppProfileCreateRequest) => Promise<boolean> | boolean
  onUpdate: (
    profileId: string,
    payload: LlamacppProfileUpdateRequest
  ) => Promise<boolean> | boolean
  onDelete: (profileId: string) => Promise<boolean> | boolean
}

interface ProfileFormState {
  name: string
  enabled: boolean
  mode: LlamacppProfileMode
  modelId: string
  modelPath: string
  mmprojModelId: string
  host: string
  port: number
  portPolicy: LlamacppPortPolicy
  autostart: boolean
  providerAlias: string
  tagsText: string
  serverArgsText: string
  serverArgsSerializationError: string | null
  restartPolicy: Record<string, unknown>
}

interface ActiveForm {
  mode: FormMode
  profile?: LlamacppProfile
}

const serializeServerArgsForForm = (value: unknown) => {
  try {
    return {
      text: JSON.stringify(value ?? {}, null, 2),
      error: null
    }
  } catch (error) {
    console.warn("[LlamacppProfilesPanel] Failed to serialize saved server_args", error)
    return {
      text: "{}",
      error: SERVER_ARGS_SERIALIZATION_ERROR
    }
  }
}

const firstAssetId = (assets: LlamacppAsset[], kind: LlamacppAsset["kind"]) =>
  assets.find((asset) => asset.kind === kind)?.asset_id || ""

const formFromProfile = (
  profile: LlamacppProfile | undefined,
  assets: LlamacppAsset[],
  mode: FormMode
): ProfileFormState => {
  const serializedServerArgs = serializeServerArgsForForm(profile?.server_args)

  return {
    name:
      mode === "duplicate" && profile
        ? `${profile.name} copy`
        : profile?.name || "",
    enabled: profile?.enabled ?? true,
    mode: profile?.mode || "chat",
    modelId: profile?.model_id || firstAssetId(assets, "gguf"),
    modelPath: profile?.model_path || "",
    mmprojModelId: profile?.mmproj_model_id || "",
    host: profile?.host || "127.0.0.1",
    port: profile?.port || 8080,
    portPolicy: profile?.port_policy || "explicit",
    autostart: profile?.autostart ?? false,
    providerAlias: profile?.provider_alias || "",
    tagsText: (profile?.tags || []).join(", "),
    serverArgsText: serializedServerArgs.text,
    serverArgsSerializationError: serializedServerArgs.error,
    restartPolicy: profile?.restart_policy || {}
  }
}

const parseTags = (value: string) =>
  value
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean)

const profileEndpoint = (profile: LlamacppProfile) => `${profile.host}:${profile.port}`

const assetOptions = (
  assets: LlamacppAsset[],
  kind: LlamacppAsset["kind"],
  selectedId?: string | null
) => {
  const options = assets
    .filter((asset) => asset.kind === kind)
    .map((asset) => ({
      label: `${asset.display_name} (${asset.asset_id})`,
      value: asset.asset_id
    }))

  if (selectedId && !options.some((option) => option.value === selectedId)) {
    options.push({ label: selectedId, value: selectedId })
  }

  return options
}

const LlamacppProfilesPanelImpl: React.FC<LlamacppProfilesPanelProps> = ({
  profiles,
  assets,
  loading = false,
  savingProfileId = null,
  error,
  onRefresh,
  onCreate,
  onUpdate,
  onDelete
}) => {
  const assetList = assets?.assets || []
  const [activeForm, setActiveForm] = React.useState<ActiveForm | null>(null)
  const [form, setForm] = React.useState<ProfileFormState>(() =>
    formFromProfile(undefined, assetList, "create")
  )
  const [formError, setFormError] = React.useState<string | null>(null)
  const savingRef = React.useRef(false)
  const [saving, setSaving] = React.useState(false)
  const pendingSave = saving || savingProfileId !== null

  const openForm = (mode: FormMode, profile?: LlamacppProfile) => {
    if (savingRef.current || savingProfileId !== null) return
    setActiveForm({ mode, profile })
    setForm(formFromProfile(profile, assetList, mode))
    setFormError(null)
  }

  const closeForm = () => {
    if (savingRef.current || savingProfileId !== null) return
    setActiveForm(null)
    setFormError(null)
  }

  const updateForm = <K extends keyof ProfileFormState>(
    key: K,
    value: ProfileFormState[K]
  ) => {
    setForm((current) => ({ ...current, [key]: value }))
  }

  const updateServerArgsText = (value: string) => {
    setFormError(null)
    setForm((current) => ({
      ...current,
      serverArgsText: value,
      serverArgsSerializationError: null
    }))
  }

  // Build the asset Select options only when the asset list or the selected
  // id changes (admin perf C-S3 / F18): every other keystroke in the profile
  // form re-renders the modal without re-filtering the asset catalog.
  const ggufOptions = React.useMemo(
    () => assetOptions(assetList, "gguf", form.modelId),
    [assetList, form.modelId]
  )
  const mmprojOptions = React.useMemo(
    () => assetOptions(assetList, "mmproj", form.mmprojModelId),
    [assetList, form.mmprojModelId]
  )

  const buildPayload = () => {
    const name = form.name.trim()
    if (!name) {
      setFormError("Profile name is required.")
      return null
    }

    const modelId = form.modelId.trim()
    const modelPath = form.modelPath.trim()
    if (!modelId && !modelPath) {
      setFormError("Model asset or model path is required.")
      return null
    }

    if (form.serverArgsSerializationError) {
      setFormError(form.serverArgsSerializationError)
      return null
    }

    let serverArgs: Record<string, unknown>
    try {
      const parsed = JSON.parse(form.serverArgsText || "{}")
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        throw new Error("Server args must be an object.")
      }
      serverArgs = parsed as Record<string, unknown>
    } catch {
      setFormError("Invalid server args JSON.")
      return null
    }

    const mmprojModelId = form.mmprojModelId.trim()
    const manualMmproj = serverArgs.mmproj
    if (
      mmprojModelId &&
      manualMmproj !== undefined &&
      manualMmproj !== null &&
      manualMmproj !== ""
    ) {
      const selectedMmproj = assetList.find(
        (asset) => asset.kind === "mmproj" && asset.asset_id === mmprojModelId
      )
      const selectedPaths = [selectedMmproj?.resolved_path, selectedMmproj?.path].filter(
        Boolean
      )
      if (selectedPaths.length > 0 && !selectedPaths.includes(String(manualMmproj))) {
        setFormError("mmproj asset conflicts with server args mmproj path.")
        return null
      }
    }

    return {
      name,
      enabled: form.enabled,
      mode: form.mode,
      model_id: modelId || null,
      model_path: modelPath || null,
      mmproj_model_id: mmprojModelId || null,
      host: form.host.trim() || "127.0.0.1",
      port: form.port,
      port_policy: form.portPolicy,
      server_args: serverArgs,
      autostart: form.autostart,
      restart_policy: form.restartPolicy,
      provider_alias: form.providerAlias.trim() || null,
      tags: parseTags(form.tagsText)
    }
  }

  const handleSave = async () => {
    if (!activeForm || savingRef.current || savingProfileId !== null) return
    const payload = buildPayload()
    if (!payload) return

    savingRef.current = true
    setSaving(true)
    try {
      const saved =
        activeForm.mode === "edit" && activeForm.profile
          ? await onUpdate(activeForm.profile.profile_id, payload)
          : await onCreate(payload)
      if (saved) {
        setActiveForm(null)
        setFormError(null)
      }
    } finally {
      savingRef.current = false
      setSaving(false)
    }
  }

  const handleDelete = async (profile: LlamacppProfile) => {
    const confirmed = window.confirm(`Delete llama.cpp profile "${profile.name}"?`)
    if (!confirmed) return
    await onDelete(profile.profile_id)
  }

  return (
    <Card
      title="Profiles"
      loading={loading}
      extra={
        <Space>
          <Button size="small" icon={<RefreshCw size={14} />} onClick={onRefresh}>
            Refresh
          </Button>
          <Button
            size="small"
            type="primary"
            icon={<Plus size={14} />}
            disabled={pendingSave}
            onClick={() => openForm("create")}
          >
            New profile
          </Button>
        </Space>
      }
      aria-label="Profiles"
    >
      <Space orientation="vertical" size="middle" className="w-full">
        {error && <DesignSystemAlert variant="error" title={error} />}

        {profiles.length === 0 ? (
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description="No saved llama.cpp profiles are available."
          />
        ) : (
          <ul
            role="list"
            aria-label="Saved profiles"
            className="m-0 list-none divide-y divide-border rounded-lg border border-border p-0"
          >
            {profiles.map((profile) => (
              <li
                key={profile.profile_id}
                className="flex flex-col gap-3 px-4 py-2 sm:flex-row sm:items-center sm:justify-between"
              >
                <Space orientation="vertical" size={4} className="min-w-0 flex-1">
                  <Space wrap size="small">
                    <Text strong>{profile.name}</Text>
                    <Tag>{profile.mode}</Tag>
                    <Tag color={profile.enabled ? "green" : "default"}>
                      {profile.enabled ? "enabled" : "disabled"}
                    </Tag>
                    {profile.autostart && <Tag color="blue">autostart</Tag>}
                    <Tag>{profile.port_policy}</Tag>
                  </Space>
                  <Space wrap size="small">
                    <Text code>{profile.profile_id}</Text>
                    <Text type="secondary">{profileEndpoint(profile)}</Text>
                    {profile.model_id && <Text type="secondary">{profile.model_id}</Text>}
                    {profile.mmproj_model_id && (
                      <Text type="secondary">{profile.mmproj_model_id}</Text>
                    )}
                  </Space>
                  {profile.tags.length > 0 && (
                    <Space wrap size="small">
                      {profile.tags.map((tag) => (
                        <Tag key={tag}>{tag}</Tag>
                      ))}
                    </Space>
                  )}
                </Space>
                <div className="flex shrink-0 flex-wrap gap-2">
                  <Button
                    size="small"
                    icon={<Edit3 size={14} />}
                    onClick={() => openForm("edit", profile)}
                    loading={savingProfileId === profile.profile_id}
                    disabled={pendingSave}
                    aria-label={`Edit ${profile.name}`}
                  >
                    Edit
                  </Button>
                  <Button
                    size="small"
                    icon={<Copy size={14} />}
                    onClick={() => openForm("duplicate", profile)}
                    disabled={pendingSave}
                    aria-label={`Duplicate ${profile.name}`}
                  >
                    Duplicate
                  </Button>
                  <Button
                    size="small"
                    danger
                    icon={<Trash2 size={14} />}
                    onClick={() => {
                      void handleDelete(profile)
                    }}
                    loading={savingProfileId === profile.profile_id}
                    disabled={pendingSave}
                    aria-label={`Delete ${profile.name}`}
                  >
                    Delete
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Space>

      <Modal
        open={Boolean(activeForm)}
        title={
          activeForm?.mode === "edit"
            ? "Edit profile"
            : activeForm?.mode === "duplicate"
              ? "Duplicate profile"
              : "New profile"
        }
        okText="Save profile"
        onOk={() => {
          void handleSave()
        }}
        onCancel={closeForm}
        confirmLoading={pendingSave}
        okButtonProps={{ disabled: pendingSave }}
        cancelButtonProps={{ disabled: pendingSave }}
        closable={!pendingSave}
        mask={{ closable: !pendingSave }}
        keyboard={!pendingSave}
        destroyOnHidden
      >
        <Space orientation="vertical" size="middle" className="w-full">
          {formError && <DesignSystemAlert variant="error" title={formError} />}
          {form.serverArgsSerializationError && (
            <DesignSystemAlert variant="error" title={form.serverArgsSerializationError} />
          )}

          <div>
            <Text>Name</Text>
            <Input
              disabled={pendingSave}
              aria-label="Profile name"
              value={form.name}
              onChange={(event) => updateForm("name", event.target.value)}
              placeholder="Vision runtime"
            />
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div>
              <Text>Mode</Text>
              <Select
              disabled={pendingSave}
                aria-label="Profile mode"
                value={form.mode}
                onChange={(value) => updateForm("mode", value)}
                options={PROFILE_MODES.map((value) => ({ label: value, value }))}
                style={{ width: "100%", marginTop: 4 }}
              />
            </div>

            <div>
              <Text>Port policy</Text>
              <Select
              disabled={pendingSave}
                aria-label="Profile port policy"
                value={form.portPolicy}
                onChange={(value) => updateForm("portPolicy", value)}
                options={PORT_POLICIES.map((value) => ({ label: value, value }))}
                style={{ width: "100%", marginTop: 4 }}
              />
            </div>

            <div>
              <Text>Host</Text>
              <Input
              disabled={pendingSave}
                aria-label="Profile host"
                value={form.host}
                onChange={(event) => updateForm("host", event.target.value)}
              />
            </div>

            <div>
              <Text>Port</Text>
              <InputNumber
              disabled={pendingSave}
                aria-label="Profile port"
                value={form.port}
                min={1}
                max={65535}
                onChange={(value) => updateForm("port", value ?? 8080)}
                style={{ width: "100%", marginTop: 4 }}
              />
            </div>
          </div>

          <div>
            <Text>Model asset</Text>
            <Select
              disabled={pendingSave}
              aria-label="Profile model"
              value={form.modelId || undefined}
              onChange={(value) => updateForm("modelId", value || "")}
              options={ggufOptions}
              placeholder="Select a GGUF asset"
              allowClear
              showSearch
              optionFilterProp="label"
              style={{ width: "100%", marginTop: 4 }}
            />
          </div>

          <div>
            <Text>mmproj asset</Text>
            <Select
              disabled={pendingSave}
              aria-label="Profile mmproj"
              value={form.mmprojModelId || undefined}
              onChange={(value) => updateForm("mmprojModelId", value || "")}
              options={mmprojOptions}
              placeholder="Optional projector asset"
              allowClear
              showSearch
              optionFilterProp="label"
              style={{ width: "100%", marginTop: 4 }}
            />
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div className="flex items-center justify-between">
              <Text>Enabled</Text>
              <Switch
              disabled={pendingSave}
                aria-label="Profile enabled"
                checked={form.enabled}
                onChange={(checked) => updateForm("enabled", checked)}
              />
            </div>

            <div className="flex items-center justify-between">
              <Text>Autostart</Text>
              <Switch
              disabled={pendingSave}
                aria-label="Profile autostart"
                checked={form.autostart}
                onChange={(checked) => updateForm("autostart", checked)}
              />
            </div>
          </div>

          <div>
            <Text>Provider alias</Text>
            <Input
              disabled={pendingSave}
              aria-label="Profile provider alias"
              value={form.providerAlias}
              onChange={(event) => updateForm("providerAlias", event.target.value)}
              placeholder="optional local provider alias"
            />
          </div>

          <div>
            <Text>Tags</Text>
            <Input
              disabled={pendingSave}
              aria-label="Profile tags"
              value={form.tagsText}
              onChange={(event) => updateForm("tagsText", event.target.value)}
              placeholder="local, vision"
            />
          </div>

          <div>
            <Text>Server args JSON</Text>
            <TextArea
              disabled={pendingSave}
              aria-label="Profile server args JSON"
              value={form.serverArgsText}
              onChange={(event) => updateServerArgsText(event.target.value)}
              rows={5}
            />
          </div>
        </Space>
      </Modal>
    </Card>
  )
}

export const LlamacppProfilesPanel = React.memo(LlamacppProfilesPanelImpl)

export default LlamacppProfilesPanel
