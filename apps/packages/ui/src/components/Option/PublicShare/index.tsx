import React, { useEffect, useRef, useState } from "react"
import { Card, Button, Input, Spin, Empty, Tag, message } from "antd"
import { Lock, Download } from "lucide-react"
import { useNavigate } from "react-router-dom"
import {
  usePublicPreview,
  useVerifySharePassword,
  useImportFromToken,
} from "@/hooks/useSharing"
import { ApiError } from "@/services/tldw/api-error"
import { usePrototypeWorkspaceStore } from "@/store/prototype-workspace"
import { ACCESS_LEVEL_LABELS, type AccessLevel, type VerifiedSharePassword } from "@/types/sharing"

interface PublicShareProps {
  token: string
}

export const PublicShare: React.FC<PublicShareProps> = ({ token }) => (
  <PublicShareEntry key={token} token={token} />
)

const PublicShareEntry: React.FC<PublicShareProps> = ({ token }) => {
  const navigate = useNavigate()
  const { data, isLoading, error } = usePublicPreview(token)
  const verifyPassword = useVerifySharePassword()
  const importToken = useImportFromToken()
  const [password, setPassword] = useState("")
  const [verifiedPassword, setVerifiedPassword] = useState<VerifiedSharePassword | null>(null)
  const active = useRef(true)
  const importing = useRef(false)

  useEffect(() => {
    active.current = true
    usePrototypeWorkspaceStore.setState({ sharePasswordHandoff: null })
    return () => { active.current = false }
  }, [])

  const handleVerifyPassword = async () => {
    try {
      const result = await verifyPassword.mutateAsync({ token, password })
      if (!active.current) return
      if (!result.verified) {
        message.error("Invalid password")
        return
      }
      setVerifiedPassword({ token, password, sharingBase: result.sharingBase })
      setPassword("")
      message.success("Password verified")
    } catch {
      if (active.current) message.error("Invalid password")
    }
  }

  const handleImport = async () => {
    if (importing.current) return
    importing.current = true
    try {
      const result = await importToken.mutateAsync(verifiedPassword ?? token)
      if (active.current) message.success(result.message || "Resource imported")
    } catch (err: unknown) {
      importing.current = false
      if (!active.current) return
      if (err instanceof ApiError && (err.errorCode === "share_server_changed" || err.status === 403)) {
        setVerifiedPassword(null)
      }
      message.error(err instanceof Error ? err.message : "Failed to import")
    }
  }

  if (isLoading) {
    return (
      <div className="flex h-screen items-center justify-center bg-background">
        <Spin size="large" />
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className="flex h-screen items-center justify-center bg-background">
        <Empty description="This share link is invalid, expired, or has been revoked." />
      </div>
    )
  }

  const needsPassword = data.is_password_protected && !verifiedPassword
  const isPrototypeWorkspace = data.resource_type === "prototype_workspace"

  const handlePrototypeContinue = () => {
    const target = `/prototype-workspaces?share_token=${encodeURIComponent(token)}`
    usePrototypeWorkspaceStore.setState({ sharePasswordHandoff: verifiedPassword })
    navigate(target)
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-background p-4">
      <Card className="w-full max-w-md shadow-lg">
        <div className="space-y-4">
          <div className="text-center">
            <h2 className="text-xl font-semibold text-text">
              {data.resource_name || "Shared Resource"}
            </h2>
            {data.resource_description && (
              <p className="mt-1 text-sm text-text-muted">
                {data.resource_description}
              </p>
            )}
          </div>

          <div className="flex justify-center gap-2">
            <Tag color="blue">
              {data.resource_type === "workspace"
                ? "Workspace"
                : data.resource_type === "prototype_workspace"
                  ? "Prototype Workspace"
                  : "Chatbook"}
            </Tag>
            <Tag>
              {ACCESS_LEVEL_LABELS[data.access_level as AccessLevel] ||
                data.access_level}
            </Tag>
          </div>

          {needsPassword ? (
            <div className="space-y-3">
              <div className="flex items-center justify-center gap-2 text-sm text-text-muted">
                <Lock className="h-4 w-4" />
                <span>This resource is password protected</span>
              </div>
              <Input.Password
                placeholder="Enter password"
                value={password}
                disabled={verifyPassword.isPending}
                onChange={(e) => setPassword(e.target.value)}
                onPressEnter={handleVerifyPassword}
              />
              <Button
                type="primary"
                block
                loading={verifyPassword.isPending}
                onClick={handleVerifyPassword}
              >
                Verify Password
              </Button>
            </div>
          ) : (
            <div className="space-y-3">
              {isPrototypeWorkspace ? (
                <>
                  <Button
                    type="primary"
                    block
                    onClick={handlePrototypeContinue}
                  >
                    Open Prototype Collaboration
                  </Button>
                  <p className="text-center text-xs text-text-muted">
                    Continue into the prototype workspace flow to exchange the
                    share link and start a collaborator session.
                  </p>
                </>
              ) : (
                <>
                  <Button
                    type="primary"
                    block
                    icon={<Download className="h-4 w-4" />}
                    loading={importToken.isPending}
                    disabled={importToken.isSuccess}
                    onClick={handleImport}
                  >
                    Import to My Account
                  </Button>
                  <p className="text-center text-xs text-text-muted">
                    You must be logged in to import this resource.
                  </p>
                </>
              )}
            </div>
          )}
        </div>
      </Card>
    </div>
  )
}

export default PublicShare
