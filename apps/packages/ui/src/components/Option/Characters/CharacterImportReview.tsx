import React from "react"
import { useTranslation } from "react-i18next"
import type { CharacterImportPreview } from "./utils"

export function CharacterImportReview({ preview }: { preview: CharacterImportPreview }) {
  const { t } = useTranslation("settings")
  const scene = preview.scene
  if (!scene) return null

  if (scene.kind === "image") {
    return (
      <p className="text-xs text-text-subtle">
        {t("manageCharacters.import.imageMetadata", {
          defaultValue:
            "The server reads image card metadata during import. After saving, export the card as V3 JSON to inspect its greetings, instructions and embedded World Info."
        })}
      </p>
    )
  }

  const fields = [
    [t("manageCharacters.import.greeting", { defaultValue: "Opening greeting" }), scene.greeting],
    [t("manageCharacters.import.system", { defaultValue: "System prompt" }), scene.systemPrompt],
    [
      t("manageCharacters.import.postHistory", { defaultValue: "Post-history instructions" }),
      scene.postHistory
    ],
    [
      t("manageCharacters.import.example", { defaultValue: "Message example" }),
      scene.messageExample
    ]
  ].filter(([, content]) => content)
  const hasFields = fields.length > 0 || scene.alternateGreetings.length > 0
  return (
    <div className="space-y-1 text-xs text-text-subtle">
      {hasFields && (
        <details>
          <summary className="cursor-pointer text-text">
            {t("manageCharacters.import.sceneFields", {
              defaultValue:
                scene.alternateGreetings.length === 1
                  ? "Greetings and prompt fields (1 alternate greeting)"
                  : "Greetings and prompt fields ({{count}} alternate greetings)",
              count: scene.alternateGreetings.length
            })}
          </summary>
          <dl className="my-2 max-h-60 space-y-2 overflow-y-auto">
            {fields.map(([label, value]) => (
              <div key={label}>
                <dt className="font-medium">{label}</dt>
                <dd className="whitespace-pre-wrap break-words text-text">{value}</dd>
              </div>
            ))}
            {scene.alternateGreetings.map((greeting, index) => (
              <div key={index}>
                <dt className="font-medium">
                  {t("manageCharacters.import.alternateGreeting", {
                    defaultValue: "Alternate greeting {{number}}",
                    number: index + 1
                  })}
                </dt>
                <dd className="whitespace-pre-wrap break-words text-text">{greeting}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
      {scene.book ? (
        <>
          <p className="font-medium text-text">
            {t("manageCharacters.import.embeddedBook", {
              defaultValue:
                scene.book.entryCount === 1
                  ? "Embedded World Info · {{name}} · 1 entry"
                  : "Embedded World Info · {{name}} · {{entries}} entries",
              name:
                scene.book.name ||
                t("manageCharacters.import.untitledBook", { defaultValue: "Untitled" }),
              entries: scene.book.entryCount ?? "?"
            })}
          </p>
          <p>
            {scene.book.fromExtension
              ? t("manageCharacters.import.reviewLegacyBook", {
                  defaultValue:
                    "Card import keeps this book inactive. After saving, export the card as V3 JSON. Import that JSON in World Books, review its rules, then attach the book to this character."
                })
              : t("manageCharacters.import.reviewBook", {
                  defaultValue:
                    "Card import keeps this book inactive. To use its lore, import the card JSON in World Books, review its rules, then attach the book to this character."
                })}
          </p>
        </>
      ) : (
        <p>
          {t("manageCharacters.import.noEmbeddedBook", {
            defaultValue: "No embedded World Info found."
          })}
        </p>
      )}
      {scene.extensionKeys.length > 0 && (
        <p className="break-words">
          {t("manageCharacters.import.cardExtensions", {
            defaultValue:
              "Card extensions include {{keys}}. Third-party plugin behavior requires its original client.",
            keys: scene.extensionKeys.join(", ")
          })}
        </p>
      )}
    </div>
  )
}
