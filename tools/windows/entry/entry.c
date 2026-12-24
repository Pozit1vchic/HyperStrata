/* UTF-16 release front door; no cmd.exe, shell expansion or fixed MAX_PATH paths.
 * Each process owns only the child it creates. Python is orchestration; weights
 * and kernels are owned by the separately built native worker. MIT. */
#define _CRT_SECURE_NO_WARNINGS
#define UNICODE 1
#define _UNICODE 1
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <stdio.h>
#include <wchar.h>
#include <stdlib.h>
#define CAP 32768
static WCHAR home[CAP], python[CAP], entry[CAP], command[CAP], tmp[CAP], picked[CAP], logfile[CAP];
static int gui; static size_t n;
static int append(WCHAR c) { if(n+1>=CAP)return 0; command[n++]=c;command[n]=0;return 1; }
/* inverse of CommandLineToArgvW, including trailing slashes inside quotes */
static int arg(const WCHAR *s){
    if(n&&!append(L' '))return 0;
    if(!append(L'"'))return 0;
    size_t slash=0;
    for(;;s++){
        if(*s==L'\\'){slash++;continue;}
        size_t k=slash*((*s==L'"'||!*s)?2:1);slash=0;
        while(k--)if(!append(L'\\'))return 0;
        if(!*s)break;
        if(*s==L'"'&&!append(L'\\'))return 0;
        if(!append(*s))return 0;
    }
    return append(L'"');
}
static int join(WCHAR *dst,const WCHAR *a,const WCHAR *b){
    if(wcslen(a)+wcslen(b)+2>CAP)return 0;
    wcscpy(dst,a);wcscat(dst,L"\\");wcscat(dst,b);return 1;
}
static int file(const WCHAR *s){DWORD a=GetFileAttributesW(s);return a!=INVALID_FILE_ATTRIBUTES&&!(a&FILE_ATTRIBUTE_DIRECTORY);}
static int fail(const WCHAR *m){if(gui)MessageBoxW(NULL,m,L"HyperStrata",MB_OK|MB_ICONERROR);else fwprintf(stderr,L"HyperStrata: %ls\n",m);return 1;}
static int find_python(void){
    DWORD nr=GetEnvironmentVariableW(L"HYPERSTRATA_PYTHON",python,CAP);
    if(nr)return nr<CAP && ((python[0]&&python[1]==L':'&&python[2]==L'\\')||(python[0]==L'\\'&&python[1]==L'\\'))&&file(python);
    if(join(python,home,L"terminal\\python\\python.exe")&&file(python))return 1;
    return join(python,home,L"terminal\\.venv\\Scripts\\python.exe")&&file(python);
}
static void cuda_path(void){
    /* Exact toolchain only, never pick another major ABI to satisfy a missing DLL. */
    WCHAR cuda[CAP],extra[CAP],sub[CAP],old[CAP]; size_t used=0; extra[0]=0;
    if(join(sub,home,L"terminal\\engine-hyper")&&GetFileAttributesW(sub)!=INVALID_FILE_ATTRIBUTES){
        wcscpy(extra,sub);used=wcslen(extra);
    }
    DWORD k=GetEnvironmentVariableW(L"CUDA_PATH_V12_9",cuda,CAP);
    if(!k){k=GetEnvironmentVariableW(L"ProgramFiles",sub,CAP);
        if(k&&k<CAP&&join(cuda,sub,L"NVIDIA GPU Computing Toolkit\\CUDA\\v12.9"))k=(DWORD)wcslen(cuda);else k=0;}
    const WCHAR *tails[]={L"bin\\x64",L"bin"};
    if(k&&k<CAP)for(int j=0;j<2;j++){
        if(!join(sub,cuda,tails[j]))continue;
        DWORD a=GetFileAttributesW(sub); if(a==INVALID_FILE_ATTRIBUTES||!(a&FILE_ATTRIBUTE_DIRECTORY))continue;
        size_t l=wcslen(sub);if(used+l+2>=CAP)continue;
        if(used)extra[used++]=L';';wcscpy(extra+used,sub);used+=l;
    }
    DWORD p=GetEnvironmentVariableW(L"PATH",old,CAP);
    if(used&&p<CAP&&used+p+2<CAP){if(p){extra[used++]=L';';wcscpy(extra+used,old);}SetEnvironmentVariableW(L"PATH",extra);}
}
static int choose(void){
    OPENFILENAMEW dialog={0}; dialog.lStructSize=sizeof(dialog);dialog.lpstrFilter=L"GGUF model (first shard for split models)\0*.gguf\0";dialog.lpstrFile=picked;dialog.nMaxFile=CAP;
    dialog.lpstrTitle=L"HyperStrata • Select a model";dialog.Flags=OFN_EXPLORER|OFN_NOCHANGEDIR|OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST;
    return GetOpenFileNameW(&dialog)?1:(CommDlgExtendedError()? -1:0);
}
static int launch(void){
    int argc=0; WCHAR **argv=CommandLineToArgvW(GetCommandLineW(),&argc);
    DWORD len=GetModuleFileNameW(NULL,home,CAP); if(!argv||!len||len>=CAP)return fail(L"Cannot resolve executable path.");
    WCHAR *base=wcsrchr(home,L'\\');if(!base)return fail(L"Invalid executable path.");*base++=0;
    gui=!_wcsicmp(base,L"hyperstrata-launcher.exe");
    int setup=!_wcsicmp(base,L"hyperstrata-setup.exe"),serve=!_wcsicmp(base,L"hyperstrata-server.exe");
    if(!join(entry,home,L"hyperstrata.py")||!file(entry))return fail(L"Runtime scripts missing. Extract the entire distribution.");
    if(!find_python())return fail(L"Compatible Python not found. Extract portable runtime or set HYPERSTRATA_PYTHON to the absolute path of your existing runtime python.exe.");
    if(!arg(python)||!arg(entry))return fail(L"Command line exceeds the Windows limit.");
    if(gui){ if(argc>2)return fail(L"Use the GUI with no arguments, or pass one model path.");
        if(argc==1){int ok=choose();if(ok<0)return fail(L"Could not open the Windows model picker.");if(!ok)return 0;}
        if(!arg(L"serve")||!arg(argc==1?picked:argv[1])||!arg(L"--open-console"))return fail(L"Model path is too long.");
    } else {
        if((setup&&!arg(L"setup"))||(serve&&!arg(L"serve")))return fail(L"Command line too long.");
        for(int i=1;i<argc;i++)if(!arg(argv[i]))return fail(L"Command line exceeds the Windows limit.");
    }
    LocalFree(argv); cuda_path();SetEnvironmentVariableW(L"PYTHONUTF8",L"1");SetEnvironmentVariableW(L"PYTHONDONTWRITEBYTECODE",L"1");
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE",L"1");SetEnvironmentVariableW(L"PYTHONHOME",NULL);SetEnvironmentVariableW(L"PYTHONPATH",NULL);
    STARTUPINFOW si={0};si.cb=sizeof(si);PROCESS_INFORMATION pi={0}; HANDLE out=INVALID_HANDLE_VALUE,in=INVALID_HANDLE_VALUE;
    if(gui){
        DWORD t=GetEnvironmentVariableW(L"LOCALAPPDATA",tmp,CAP);if(!t||t>=CAP||!join(logfile,tmp,L"HyperStrata"))return fail(L"Cannot locate LOCALAPPDATA.");
        if(!CreateDirectoryW(logfile,NULL)&&GetLastError()!=ERROR_ALREADY_EXISTS)return fail(L"Cannot create log directory.");
        WCHAR name[120];swprintf(name,120,L"launcher-%lu-%llu.log",(unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64());
        wcscpy(tmp,logfile);if(!join(logfile,tmp,name))return fail(L"Log path too long.");
        SECURITY_ATTRIBUTES sa={sizeof(sa),NULL,TRUE};
        out=CreateFileW(logfile,GENERIC_WRITE,FILE_SHARE_READ,&sa,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,NULL);
        in=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
        if(out==INVALID_HANDLE_VALUE||in==INVALID_HANDLE_VALUE)return fail(L"Cannot create launcher log.");
        si.dwFlags=STARTF_USESTDHANDLES;si.hStdError=out;si.hStdOutput=out;si.hStdInput=in;
    }
    /* Preserve caller cwd (relative model paths). No shell is involved. */
    BOOL ok=CreateProcessW(python,command,NULL,NULL,TRUE,gui?CREATE_NO_WINDOW:0,NULL,NULL,&si,&pi);
    if(gui){CloseHandle(out);CloseHandle(in);}
    if(!ok)return fail(L"Could not start Python. Re-extract the full runtime and check DLL availability.");
    CloseHandle(pi.hThread);DWORD code=1;WaitForSingleObject(pi.hProcess,INFINITE);GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);
    if(gui&&code){MessageBoxW(NULL,logfile,L"HyperStrata startup failed • details in this log",MB_OK|MB_ICONERROR);}
    return (int)code;
}
int wmain(void){return launch();}
int WINAPI wWinMain(HINSTANCE i,HINSTANCE p,LPWSTR s,int nShow){(void)i;(void)p;(void)s;(void)nShow;return launch();}
