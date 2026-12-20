import { Storage } from "@plasmohq/storage"
import { useStorage } from "@plasmohq/storage/hook"
import type { NotificationInstance } from "antd/es/notification/interface"
import { useCallback, useMemo, type ChangeEvent } from "react"

import { requirePersistentStorage } from "@/utils/persistent-storage"
import { toBase64 } from "@/utils/to-source"

const personaImageKey = "chatUserPersonaImage"
const portraitVisibilityKey = "chatShowCharacterPortraits"
const maxPersonaImageBytes = 5 * 1024 * 1024

export const usePersonaImageActions = (
  t: (key: string, options: { defaultValue: string }) => string,
  notification: Pick<NotificationInstance, "error" | "success" | "warning">,
  namespace: "option:characters" | "sidepanel:characterSelect"
) => {
  const [userPersonaImage] = useStorage(personaImageKey, "")
  const storage = useMemo(() => new Storage(), [])

  const writePersonaImage = useCallback(async (value: string) => {
    requirePersistentStorage(storage)
    // The picker and message watchers receive the image after the storage write.
    await storage.set(personaImageKey, value)
  }, [storage])

  const reportFailure = useCallback((key: string, defaultValue: string) => {
    notification.error({
      message: t("common:error.label", { defaultValue: "Error" }),
      description: t(key, { defaultValue })
    })
  }, [notification, t])

  const handlePersonaImageFile = useCallback(async (event: ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget
    const file = input.files?.[0]
    if (!file) return

    try {
      if (!file.type.startsWith("image/")) {
        reportFailure("common:upload.imageRequired", "Please select an image file.")
        return
      }
      if (file.size > maxPersonaImageBytes) {
        reportFailure("common:upload.imageTooLarge", "Please choose a smaller image (around 5 MB or less).")
        return
      }

      const dataUrl = await toBase64(file).catch(() => null)
      if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:image/")) {
        reportFailure("common:requestError.portraitImageReadFailed", "Could not read this image. Choose another image and try again.")
        return
      }

      try {
        await writePersonaImage(dataUrl)
      } catch {
        reportFailure("common:requestError.personaImageSaveFailed", "Could not save your image. Choose a smaller image or check your browser storage settings.")
        return
      }

      try {
        await storage.set(portraitVisibilityKey, true)
      } catch {
        notification.warning({
          message: t("common:requestError.personaImageVisibilityFailed", {
            defaultValue: "Your image was saved. Check the large portraits setting to display it."
          })
        })
        return
      }

      notification.success({
        message: t(`${namespace}.personaImageSaved`, { defaultValue: "Persona image updated" })
      })
    } finally {
      input.value = ""
    }
  }, [namespace, notification, reportFailure, storage, t, writePersonaImage])

  const removePersonaImage = useCallback(async () => {
    try {
      await writePersonaImage("")
    } catch {
      reportFailure("common:requestError.personaImageRemoveFailed", "Could not remove your image. Check your browser storage settings and try again.")
      return
    }

    notification.success({
      message: t(`${namespace}.personaImageRemoved`, { defaultValue: "Persona image removed" })
    })
  }, [namespace, notification, reportFailure, t, writePersonaImage])

  return { userPersonaImage, handlePersonaImageFile, removePersonaImage }
}
