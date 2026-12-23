Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = dir

venvPy = dir & "\.venv\Scripts\python.exe"
venvPyw = dir & "\.venv\Scripts\pythonw.exe"
sitePkg = dir & "\.venv\Lib\site-packages"

ready = False
If fso.FileExists(venvPyw) And fso.FileExists(venvPy) _
    And fso.FolderExists(sitePkg & "\PySide6") _
    And fso.FolderExists(sitePkg & "\PIL") _
    And fso.FolderExists(sitePkg & "\numpy") _
    And fso.FolderExists(sitePkg & "\cv2") Then
    If sh.Run("""" & venvPy & """ -V", 0, True) = 0 Then
        ready = True
    End If
End If

If ready Then
    sh.Run """" & venvPyw & """ -m src.main", 0, False
Else
    sh.Run """" & dir & "\start_companion.bat""", 1, False
End If
